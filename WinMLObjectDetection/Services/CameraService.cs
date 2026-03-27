using Windows.Graphics.Imaging;
using Windows.Media.Capture;
using Windows.Media.Capture.Frames;
using Windows.Media.MediaProperties;

namespace WinMLObjectDetection.Services;

public sealed class CameraService : IDisposable
{
    private MediaCapture? _mediaCapture;
    private MediaFrameReader? _frameReader;
    private SoftwareBitmap? _latestBitmap;
    private readonly object _bitmapLock = new();
    private bool _disposed;

    public event Action<SoftwareBitmap>? FrameArrived;

    public async Task<IReadOnlyList<string>> GetAvailableCamerasAsync()
    {
        var devices = await Windows.Devices.Enumeration.DeviceInformation.FindAllAsync(
            Windows.Devices.Enumeration.DeviceClass.VideoCapture);
        return devices.Select(d => d.Name).ToList();
    }

    public async Task StartAsync(int cameraIndex = 0)
    {
        await StopAsync();

        var devices = await Windows.Devices.Enumeration.DeviceInformation.FindAllAsync(
            Windows.Devices.Enumeration.DeviceClass.VideoCapture);

        if (devices.Count == 0)
            throw new InvalidOperationException("No cameras found.");

        if (cameraIndex >= devices.Count)
            cameraIndex = 0;

        _mediaCapture = new MediaCapture();
        await _mediaCapture.InitializeAsync(new MediaCaptureInitializationSettings
        {
            VideoDeviceId = devices[cameraIndex].Id,
            StreamingCaptureMode = StreamingCaptureMode.Video,
            MemoryPreference = MediaCaptureMemoryPreference.Cpu
        });

        // Find a color video source
        var sourceInfo = _mediaCapture.FrameSources
            .Where(kv => kv.Value.Info.MediaStreamType == MediaStreamType.VideoPreview
                      || kv.Value.Info.MediaStreamType == MediaStreamType.VideoRecord)
            .Select(kv => kv.Value)
            .FirstOrDefault()
            ?? throw new InvalidOperationException("No suitable video frame source found.");

        _frameReader = await _mediaCapture.CreateFrameReaderAsync(
            sourceInfo,
            MediaEncodingSubtypes.Bgra8);

        _frameReader.FrameArrived += OnFrameArrived;
        var status = await _frameReader.StartAsync();

        if (status != MediaFrameReaderStartStatus.Success)
            throw new InvalidOperationException($"Frame reader failed to start: {status}");
    }

    public async Task StopAsync()
    {
        if (_frameReader != null)
        {
            _frameReader.FrameArrived -= OnFrameArrived;
            await _frameReader.StopAsync();
            _frameReader.Dispose();
            _frameReader = null;
        }

        _mediaCapture?.Dispose();
        _mediaCapture = null;
    }

    /// <summary>
    /// Gets a copy of the latest captured frame. Caller owns the returned bitmap.
    /// </summary>
    public SoftwareBitmap? GetLatestFrame()
    {
        lock (_bitmapLock)
        {
            return _latestBitmap != null
                ? SoftwareBitmap.Copy(_latestBitmap)
                : null;
        }
    }

    private void OnFrameArrived(MediaFrameReader sender, MediaFrameArrivedEventArgs args)
    {
        using var frame = sender.TryAcquireLatestFrame();
        var bitmap = frame?.VideoMediaFrame?.SoftwareBitmap;
        if (bitmap == null) return;

        // Convert to Bgra8 + premultiplied alpha so it can be displayed and processed
        var converted = SoftwareBitmap.Convert(bitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);

        lock (_bitmapLock)
        {
            _latestBitmap?.Dispose();
            _latestBitmap = converted;
        }

        FrameArrived?.Invoke(converted);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _frameReader?.Dispose();
        _mediaCapture?.Dispose();

        lock (_bitmapLock)
        {
            _latestBitmap?.Dispose();
            _latestBitmap = null;
        }
    }
}
