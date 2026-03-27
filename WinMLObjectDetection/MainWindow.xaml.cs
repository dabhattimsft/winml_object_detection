using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.UI;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Media.Imaging;
using Microsoft.UI.Xaml.Shapes;
using Windows.Graphics.Imaging;
using Windows.Storage;
using Windows.Storage.Pickers;
using Windows.Storage.Streams;
using WinMLObjectDetection.Models;
using WinMLObjectDetection.Services;

namespace WinMLObjectDetection;

public sealed partial class MainWindow : Window
{
    private readonly CameraService _cameraService = new();
    private readonly ObjectDetectionService _detectionService = new();
    private readonly DispatcherQueueTimer _inferenceTimer;
    private readonly DispatcherQueueTimer _previewTimer;
    private readonly Stopwatch _fpsStopwatch = Stopwatch.StartNew();
    private bool _initialized;

    private SoftwareBitmapSource? _bitmapSource;
    private int _frameCount;
    private long _lastFpsTick;
    private bool _isDetecting;
    private bool _inferenceRunning;
    private float _confidenceThreshold = 0.5f;
    private List<DetectionResult> _lastDetections = [];

    // Deterministic colors for bounding boxes per class
    private static readonly Windows.UI.Color[] BoxColors =
    [
        Colors.Red, Colors.LimeGreen, Colors.DodgerBlue, Colors.Orange,
        Colors.Magenta, Colors.Cyan, Colors.Yellow, Colors.Coral,
        Colors.MediumPurple, Colors.SpringGreen, Colors.Tomato, Colors.DeepSkyBlue,
        Colors.Gold, Colors.HotPink, Colors.LawnGreen, Colors.Turquoise
    ];

    public MainWindow()
    {
        InitializeComponent();

        Title = "WinML Object Detection";
        ExtendsContentIntoTitleBar = true;

        _inferenceTimer = DispatcherQueue.CreateTimer();
        _inferenceTimer.Interval = TimeSpan.FromMilliseconds(100); // inference runs less often than preview
        _inferenceTimer.Tick += InferenceTimer_Tick;
        _inferenceTimer.IsRepeating = true;

        // Preview timer runs continuously to show camera feed even when detection is off
        _previewTimer = DispatcherQueue.CreateTimer();
        _previewTimer.Interval = TimeSpan.FromMilliseconds(33);
        _previewTimer.Tick += PreviewTimer_Tick;
        _previewTimer.IsRepeating = true;

        Activated += MainWindow_Activated;
    }

    private async void MainWindow_Activated(object sender, WindowActivatedEventArgs args)
    {
        if (_initialized) return;
        _initialized = true;

        // Initialize Windows ML execution providers first
        await InitializeExecutionProvidersAsync();

        await InitializeCamerasAsync();
        await TryAutoLoadModelAsync();
    }

    private async Task InitializeExecutionProvidersAsync()
    {
        try
        {
            var epService = ExecutionProviderService.Instance;
            var progress = new Progress<string>(msg =>
            {
                EpStatusText.Text = msg;
            });

            await epService.InitializeAsync(progress);

            // Populate the EP combo box with discovered devices
            ProviderComboBox.Items.Clear();
            var choices = epService.GetDeviceChoices();
            foreach (var (displayName, device) in choices)
            {
                ProviderComboBox.Items.Add(new ComboBoxItem
                {
                    Content = displayName,
                    Tag = device
                });
            }

            if (ProviderComboBox.Items.Count > 0)
                ProviderComboBox.SelectedIndex = 0;

            ProviderComboBox.IsEnabled = true;
            EpStatusText.Text = $"{choices.Count} EP device(s) available.";
        }
        catch (Exception ex)
        {
            EpStatusText.Text = $"EP init failed: {ex.Message}";
            // Add a CPU fallback so the app still works
            ProviderComboBox.Items.Clear();
            ProviderComboBox.Items.Add(new ComboBoxItem { Content = "CPU (fallback)", Tag = null });
            ProviderComboBox.SelectedIndex = 0;
            ProviderComboBox.IsEnabled = true;
        }
    }

    private async Task TryAutoLoadModelAsync()
    {
        // Auto-load model from Models directory if present
        var modelPath = System.IO.Path.Combine(AppContext.BaseDirectory, "Models", "yolov4.onnx");
        if (!System.IO.File.Exists(modelPath)) return;

        try
        {
            StatusText.Text = "Auto-loading yolov4.onnx...";
            var device = GetSelectedDevice();
            var deviceName = GetSelectedDeviceName();
            await Task.Run(() => _detectionService.LoadModel(modelPath, device));
            ModelPathText.Text = "yolov4.onnx (auto)";
            StatusText.Text = $"Model loaded ({deviceName}).";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Auto-load failed: {ex.Message}";
        }
    }

    private async Task InitializeCamerasAsync()
    {
        try
        {
            var cameras = await _cameraService.GetAvailableCamerasAsync();
            foreach (var cam in cameras)
                CameraComboBox.Items.Add(new ComboBoxItem { Content = cam });

            if (CameraComboBox.Items.Count > 0)
                CameraComboBox.SelectedIndex = 0;

            StatusText.Text = cameras.Count > 0
                ? "Camera ready. Load an ONNX model to begin."
                : "No cameras detected.";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Camera init error: {ex.Message}";
        }
    }

    private async void CameraComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (CameraComboBox.SelectedIndex < 0) return;

        try
        {
            StatusText.Text = "Starting camera...";
            await _cameraService.StartAsync(CameraComboBox.SelectedIndex);
            _previewTimer.Start();
            StatusText.Text = "Camera streaming.";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Camera error: {ex.Message}";
        }
    }

    private async void LoadModel_Click(object sender, RoutedEventArgs e)
    {
        var picker = new FileOpenPicker();
        picker.FileTypeFilter.Add(".onnx");
        picker.SuggestedStartLocation = PickerLocationId.DocumentsLibrary;

        // WinUI 3 requires initializing the picker with the window handle
        var hwnd = WinRT.Interop.WindowNative.GetWindowHandle(this);
        WinRT.Interop.InitializeWithWindow.Initialize(picker, hwnd);

        var file = await picker.PickSingleFileAsync();
        if (file == null) return;

        try
        {
            StatusText.Text = "Loading model...";
            LoadModelButton.IsEnabled = false;

            var device = GetSelectedDevice();
            var deviceName = GetSelectedDeviceName();
            await Task.Run(() => _detectionService.LoadModel(file.Path, device));

            ModelPathText.Text = file.Name;
            StatusText.Text = $"Model loaded ({deviceName}).";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Model load failed: {ex.Message}";
        }
        finally
        {
            LoadModelButton.IsEnabled = true;
        }
    }

    private void ProviderComboBox_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!_detectionService.IsModelLoaded) return;

        var device = GetSelectedDevice();
        var deviceName = GetSelectedDeviceName();
        try
        {
            StatusText.Text = $"Switching to {deviceName}...";
            _detectionService.SwitchProvider(device);
            StatusText.Text = $"Using {deviceName}.";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Provider switch failed: {ex.Message}";
        }
    }

    private void ConfidenceSlider_ValueChanged(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e)
    {
        _confidenceThreshold = (float)e.NewValue;
        if (ThresholdValueText != null)
            ThresholdValueText.Text = _confidenceThreshold.ToString("F2");
    }

    private void DetectionToggle_Toggled(object sender, RoutedEventArgs e)
    {
        if (DetectionToggle.IsOn)
        {
            if (!_detectionService.IsModelLoaded)
            {
                StatusText.Text = "Load a model first.";
                DetectionToggle.IsOn = false;
                return;
            }
            _isDetecting = true;
            _lastFpsTick = _fpsStopwatch.ElapsedMilliseconds;
            _frameCount = 0;
            _inferenceTimer.Start();
            StatusText.Text = "Detection running.";
        }
        else
        {
            _isDetecting = false;
            _inferenceTimer.Stop();
            StatusText.Text = "Detection paused.";
        }
    }

    private async void PreviewTimer_Tick(DispatcherQueueTimer sender, object args)
    {
        // Always show live camera preview
        var frame = _cameraService.GetLatestFrame();
        if (frame == null) return;

        try
        {
            await UpdatePreviewAsync(frame);

            // Re-draw last detection overlays on fresh preview if detecting
            if (_isDetecting && _lastDetections.Count > 0)
            {
                DrawDetections(_lastDetections, frame.PixelWidth, frame.PixelHeight);
            }
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"Preview error: {ex.Message}");
        }
        finally
        {
            frame.Dispose();
        }
    }

    private async void InferenceTimer_Tick(DispatcherQueueTimer sender, object args)
    {
        if (!_isDetecting) return;

        // Prevent overlapping inference calls
        if (_inferenceRunning) return;
        _inferenceRunning = true;

        var frame = _cameraService.GetLatestFrame();
        if (frame == null)
        {
            _inferenceRunning = false;
            return;
        }

        try
        {
            // Extract pixel data on UI thread (SoftwareBitmap can't cross threads)
            var (pixels, width, height) = ObjectDetectionService.ExtractPixels(frame);
            frame.Dispose();
            frame = null;

            // Build tensor and run inference on background thread
            var detections = await Task.Run(() =>
            {
                var tensor = _detectionService.CreateTensorFromPixels(pixels, width, height);
                return _detectionService.RunInference(tensor, _confidenceThreshold);
            });

            _lastDetections = detections;
            _frameCount++;

            // Update FPS every second
            long now = _fpsStopwatch.ElapsedMilliseconds;
            if (now - _lastFpsTick >= 1000)
            {
                double fps = _frameCount * 1000.0 / (now - _lastFpsTick);
                FpsText.Text = fps.ToString("F1");
                _frameCount = 0;
                _lastFpsTick = now;
            }

            InferenceTimeText.Text = $"{_detectionService.LastInferenceTimeMs:F1} ms";
            ObjectCountText.Text = detections.Count.ToString();

            // Update detections list
            DetectionsListView.ItemsSource = detections.Select(d => d.ToString()).ToList();
        }
        catch (Exception ex)
        {
            Debug.WriteLine($"Detection error: {ex.Message}");
            StatusText.Text = $"Detection error: {ex.Message}";
        }
        finally
        {
            frame?.Dispose();
            _inferenceRunning = false;
        }
    }

    private async Task UpdatePreviewAsync(SoftwareBitmap bitmap)
    {
        _bitmapSource ??= new SoftwareBitmapSource();

        // SoftwareBitmapSource requires Bgra8 + Premultiplied
        SoftwareBitmap displayBitmap;
        if (bitmap.BitmapPixelFormat != BitmapPixelFormat.Bgra8
            || bitmap.BitmapAlphaMode != BitmapAlphaMode.Premultiplied)
        {
            displayBitmap = SoftwareBitmap.Convert(bitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
        }
        else
        {
            displayBitmap = SoftwareBitmap.Copy(bitmap);
        }

        await _bitmapSource.SetBitmapAsync(displayBitmap);
        PreviewImage.Source = _bitmapSource;

        displayBitmap.Dispose();
    }

    private void DrawDetections(List<DetectionResult> detections, int frameWidth, int frameHeight)
    {
        OverlayCanvas.Children.Clear();

        // Match canvas size to the rendered image size
        double canvasWidth = PreviewImage.ActualWidth;
        double canvasHeight = PreviewImage.ActualHeight;

        if (canvasWidth <= 0 || canvasHeight <= 0) return;

        OverlayCanvas.Width = canvasWidth;
        OverlayCanvas.Height = canvasHeight;

        // Compute letterbox offset if image is Uniform-stretched
        double imageAspect = (double)frameWidth / frameHeight;
        double canvasAspect = canvasWidth / canvasHeight;
        double renderW, renderH, offsetX = 0, offsetY = 0;

        if (imageAspect > canvasAspect)
        {
            renderW = canvasWidth;
            renderH = canvasWidth / imageAspect;
            offsetY = (canvasHeight - renderH) / 2;
        }
        else
        {
            renderH = canvasHeight;
            renderW = canvasHeight * imageAspect;
            offsetX = (canvasWidth - renderW) / 2;
        }

        foreach (var det in detections)
        {
            int colorIdx = Math.Abs(det.Label.GetHashCode()) % BoxColors.Length;
            var color = BoxColors[colorIdx];

            double x = det.X * renderW + offsetX;
            double y = det.Y * renderH + offsetY;
            double w = det.Width * renderW;
            double h = det.Height * renderH;

            // Bounding box rectangle
            var rect = new Rectangle
            {
                Stroke = new SolidColorBrush(color),
                StrokeThickness = 2,
                Width = w,
                Height = h,
                RadiusX = 2,
                RadiusY = 2
            };
            Canvas.SetLeft(rect, x);
            Canvas.SetTop(rect, y);
            OverlayCanvas.Children.Add(rect);

            // Label background
            var labelText = $"{det.Label} {det.Confidence:P0}";

            var label = new TextBlock
            {
                Text = labelText,
                FontSize = 12,
                Foreground = new SolidColorBrush(Colors.White),
                Padding = new Thickness(4, 2, 4, 2)
            };

            var labelBg = new Border
            {
                Background = new SolidColorBrush(color),
                CornerRadius = new CornerRadius(2),
                Child = label,
                Opacity = 0.85
            };

            Canvas.SetLeft(labelBg, x);
            Canvas.SetTop(labelBg, Math.Max(0, y - 20));
            OverlayCanvas.Children.Add(labelBg);
        }
    }

    private async void Screenshot_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            var frame = _cameraService.GetLatestFrame();
            if (frame == null)
            {
                StatusText.Text = "No frame available for screenshot.";
                return;
            }

            var picker = new FileSavePicker();
            picker.SuggestedStartLocation = PickerLocationId.PicturesLibrary;
            picker.FileTypeChoices.Add("PNG Image", [".png"]);
            picker.SuggestedFileName = $"detection_{DateTime.Now:yyyyMMdd_HHmmss}";

            var hwnd = WinRT.Interop.WindowNative.GetWindowHandle(this);
            WinRT.Interop.InitializeWithWindow.Initialize(picker, hwnd);

            var file = await picker.PickSaveFileAsync();
            if (file == null)
            {
                frame.Dispose();
                return;
            }

            await SaveFrameWithDetectionsAsync(frame, _lastDetections, file);
            frame.Dispose();

            StatusText.Text = $"Screenshot saved: {file.Name}";
        }
        catch (Exception ex)
        {
            StatusText.Text = $"Screenshot failed: {ex.Message}";
        }
    }

    /// <summary>
    /// Saves the frame as a PNG, burning detection boxes into the image.
    /// </summary>
    private static async Task SaveFrameWithDetectionsAsync(
        SoftwareBitmap frame, List<DetectionResult> detections, StorageFile file)
    {
        // Convert to Bgra8 writable bitmap to draw boxes
        var bgra = frame.BitmapPixelFormat != BitmapPixelFormat.Bgra8
            ? SoftwareBitmap.Convert(frame, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied)
            : SoftwareBitmap.Copy(frame);

        int w = bgra.PixelWidth;
        int h = bgra.PixelHeight;
        var pixels = new byte[w * h * 4];

        // Read pixels from bitmap
        var ibuffer = new Windows.Storage.Streams.Buffer((uint)pixels.Length);
        bgra.CopyToBuffer(ibuffer);
        using (var reader = DataReader.FromBuffer(ibuffer))
        {
            reader.ReadBytes(pixels);
        }

        // Draw simple box outlines
        foreach (var det in detections)
        {
            int x1 = (int)(det.X * w);
            int y1 = (int)(det.Y * h);
            int x2 = (int)((det.X + det.Width) * w);
            int y2 = (int)((det.Y + det.Height) * h);

            x1 = Math.Clamp(x1, 0, w - 1);
            x2 = Math.Clamp(x2, 0, w - 1);
            y1 = Math.Clamp(y1, 0, h - 1);
            y2 = Math.Clamp(y2, 0, h - 1);

            // Draw horizontal lines (top and bottom)
            for (int x = x1; x <= x2; x++)
            {
                SetPixel(pixels, w, x, y1, 0, 255, 0); // green
                SetPixel(pixels, w, x, y2, 0, 255, 0);
            }
            // Draw vertical lines (left and right)
            for (int y = y1; y <= y2; y++)
            {
                SetPixel(pixels, w, x1, y, 0, 255, 0);
                SetPixel(pixels, w, x2, y, 0, 255, 0);
            }
        }

        // Write modified pixels back
        using (var writer = new DataWriter())
        {
            writer.WriteBytes(pixels);
            bgra.CopyFromBuffer(writer.DetachBuffer());
        }

        // Encode to PNG
        using var stream = await file.OpenAsync(FileAccessMode.ReadWrite);
        var encoder = await BitmapEncoder.CreateAsync(BitmapEncoder.PngEncoderId, stream);
        encoder.SetSoftwareBitmap(bgra);
        await encoder.FlushAsync();

        bgra.Dispose();
    }

    private static void SetPixel(byte[] pixels, int stride, int x, int y, byte r, byte g, byte b)
    {
        int idx = (y * stride + x) * 4;
        if (idx + 3 >= pixels.Length) return;
        pixels[idx + 0] = b;     // B
        pixels[idx + 1] = g;     // G
        pixels[idx + 2] = r;     // R
        pixels[idx + 3] = 255;   // A
    }

    private OrtEpDevice? GetSelectedDevice()
    {
        if (ProviderComboBox.SelectedItem is ComboBoxItem item)
            return item.Tag as OrtEpDevice;
        return null;
    }

    private string GetSelectedDeviceName()
    {
        if (ProviderComboBox.SelectedItem is ComboBoxItem item)
            return item.Content?.ToString() ?? "CPU";
        return "CPU";
    }

    private async void Window_Closed(object sender, WindowEventArgs args)
    {
        _inferenceTimer.Stop();
        _previewTimer.Stop();
        _isDetecting = false;

        await _cameraService.StopAsync();
        _cameraService.Dispose();
        _detectionService.Dispose();
    }
}
