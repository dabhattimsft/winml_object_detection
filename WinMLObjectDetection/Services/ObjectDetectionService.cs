using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Windows.Graphics.Imaging;
using Windows.Storage.Streams;
using WinMLObjectDetection.Models;

namespace WinMLObjectDetection.Services;

public sealed class ObjectDetectionService : IDisposable
{
    // Standard YOLOv4 input dimensions
    private const int ModelInputWidth = 416;
    private const int ModelInputHeight = 416;
    private const int NumClasses = 80;

    // YOLOv4 anchors for 3 scales (from darknet cfg)
    // Scale 0 (52x52 - small objects): anchors 12,16  19,36  40,28
    // Scale 1 (26x26 - medium objects): anchors 36,75  76,55  72,146
    // Scale 2 (13x13 - large objects): anchors 142,110  192,243  459,401
    private static readonly int[][] Anchors =
    [
        [12, 16, 19, 36, 40, 28],
        [36, 75, 76, 55, 72, 146],
        [142, 110, 192, 243, 459, 401]
    ];

    private static readonly int[] GridSizes = [52, 26, 13];

    private InferenceSession? _session;
    private string? _modelPath;
    private OrtEpDevice? _currentDevice;
    private bool _disposed;
    private bool _isNhwc; // true if model expects NHWC input

    public double LastInferenceTimeMs { get; private set; }
    public bool IsModelLoaded => _session != null;

    /// <summary>
    /// Loads an ONNX model using a specific OrtEpDevice from the Windows ML catalog.
    /// Falls back to default SessionOptions (CPU) if no device is specified.
    /// </summary>
    public void LoadModel(string modelPath, OrtEpDevice? device = null)
    {
        _session?.Dispose();
        _session = null;

        _modelPath = modelPath;
        _currentDevice = device;

        var options = new SessionOptions();
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        if (device != null)
        {
            var epService = ExecutionProviderService.Instance;
            if (epService.OrtEnvironment != null)
            {
                options.AppendExecutionProvider(
                    epService.OrtEnvironment,
                    [device],
                    new Dictionary<string, string>());
            }
        }

        _session = new InferenceSession(modelPath, options);

        // Detect input layout from model metadata
        var inputDims = _session.InputMetadata.First().Value.Dimensions;
        // NHWC: last dim is 3; NCHW: second dim is 3
        _isNhwc = inputDims.Length >= 4 && inputDims[^1] == 3;
    }

    /// <summary>
    /// Legacy overload: loads model with a string provider name.
    /// Maps "DirectML" to the first DML EP device, otherwise uses CPU default.
    /// </summary>
    public void LoadModel(string modelPath, string provider)
    {
        OrtEpDevice? device = null;
        var epService = ExecutionProviderService.Instance;

        if (epService.IsInitialized && !string.Equals(provider, "CPU", StringComparison.OrdinalIgnoreCase))
        {
            // Find matching device from registered EPs
            device = epService.AvailableDevices
                .FirstOrDefault(d => d.EpName.Contains(provider, StringComparison.OrdinalIgnoreCase));
        }

        LoadModel(modelPath, device);
    }

    public void SwitchProvider(OrtEpDevice? device)
    {
        if (_modelPath == null) return;
        LoadModel(_modelPath, device);
    }

    public void SwitchProvider(string provider)
    {
        if (_modelPath == null) return;
        LoadModel(_modelPath, provider);
    }

    public List<DetectionResult> Detect(SoftwareBitmap bitmap, float confidenceThreshold = 0.5f)
    {
        if (_session == null)
            return [];

        // Extract pixel data from SoftwareBitmap (must be called on the same thread
        // that owns the bitmap — typically the UI thread)
        var inputTensor = PreprocessBitmap(bitmap, _isNhwc);
        return RunInference(inputTensor, confidenceThreshold);
    }

    /// <summary>
    /// Runs inference with a pre-built tensor. Thread-safe — can be called from any thread.
    /// </summary>
    internal List<DetectionResult> RunInference(DenseTensor<float> inputTensor, float confidenceThreshold = 0.5f)
    {
        if (_session == null)
            return [];

        var inputName = _session.InputNames[0];

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
        };

        var sw = Stopwatch.StartNew();
        using var results = _session.Run(inputs);
        sw.Stop();
        LastInferenceTimeMs = sw.Elapsed.TotalMilliseconds;

        return PostProcess(results, confidenceThreshold);
    }

    /// <summary>
    /// Extracts pixel data from a SoftwareBitmap into a byte array.
    /// Must be called on the thread that owns the bitmap.
    /// </summary>
    internal static (byte[] pixels, int width, int height) ExtractPixels(SoftwareBitmap bitmap)
    {
        SoftwareBitmap bgra;
        if (bitmap.BitmapPixelFormat != BitmapPixelFormat.Bgra8)
            bgra = SoftwareBitmap.Convert(bitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
        else
            bgra = bitmap;

        int w = bgra.PixelWidth;
        int h = bgra.PixelHeight;
        var pixels = new byte[w * h * 4];

        var ibuffer = new Windows.Storage.Streams.Buffer((uint)pixels.Length);
        bgra.CopyToBuffer(ibuffer);
        using (var reader = DataReader.FromBuffer(ibuffer))
        {
            reader.ReadBytes(pixels);
        }

        if (!ReferenceEquals(bgra, bitmap))
            bgra.Dispose();

        return (pixels, w, h);
    }

    /// <summary>
    /// Creates an input tensor from raw BGRA pixel data.
    /// Thread-safe — can be called from any thread.
    /// </summary>
    internal DenseTensor<float> CreateTensorFromPixels(byte[] srcBuffer, int srcW, int srcH)
    {
        return BuildTensor(srcBuffer, srcW, srcH, _isNhwc);
    }

    /// <summary>
    /// Converts a Bgra8 SoftwareBitmap to a [1,416,416,3] NHWC or [1,3,416,416] NCHW float tensor.
    /// </summary>
    private static DenseTensor<float> PreprocessBitmap(SoftwareBitmap bitmap, bool nhwc)
    {
        SoftwareBitmap bgra;
        if (bitmap.BitmapPixelFormat != BitmapPixelFormat.Bgra8)
            bgra = SoftwareBitmap.Convert(bitmap, BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);
        else
            bgra = bitmap;

        int srcW = bgra.PixelWidth;
        int srcH = bgra.PixelHeight;
        var srcBuffer = new byte[srcW * srcH * 4];

        var ibuffer = new Windows.Storage.Streams.Buffer((uint)srcBuffer.Length);
        bgra.CopyToBuffer(ibuffer);
        using (var reader = DataReader.FromBuffer(ibuffer))
        {
            reader.ReadBytes(srcBuffer);
        }

        if (!ReferenceEquals(bgra, bitmap))
            bgra.Dispose();

        return BuildTensor(srcBuffer, srcW, srcH, nhwc);
    }

    /// <summary>
    /// Builds an input tensor from raw BGRA pixel data. Thread-safe.
    /// </summary>
    internal static DenseTensor<float> BuildTensor(byte[] srcBuffer, int srcW, int srcH, bool nhwc)
    {
        float xRatio = (float)srcW / ModelInputWidth;
        float yRatio = (float)srcH / ModelInputHeight;

        if (nhwc)
        {
            // NHWC: [1, 416, 416, 3]
            var tensor = new DenseTensor<float>([1, ModelInputHeight, ModelInputWidth, 3]);
            for (int y = 0; y < ModelInputHeight; y++)
            {
                int srcY = Math.Min((int)(y * yRatio), srcH - 1);
                for (int x = 0; x < ModelInputWidth; x++)
                {
                    int srcX = Math.Min((int)(x * xRatio), srcW - 1);
                    int idx = (srcY * srcW + srcX) * 4;

                    tensor[0, y, x, 0] = srcBuffer[idx + 2] / 255f; // R
                    tensor[0, y, x, 1] = srcBuffer[idx + 1] / 255f; // G
                    tensor[0, y, x, 2] = srcBuffer[idx + 0] / 255f; // B
                }
            }
            return tensor;
        }
        else
        {
            // NCHW: [1, 3, 416, 416]
            var tensor = new DenseTensor<float>([1, 3, ModelInputHeight, ModelInputWidth]);
            for (int y = 0; y < ModelInputHeight; y++)
            {
                int srcY = Math.Min((int)(y * yRatio), srcH - 1);
                for (int x = 0; x < ModelInputWidth; x++)
                {
                    int srcX = Math.Min((int)(x * xRatio), srcW - 1);
                    int idx = (srcY * srcW + srcX) * 4;

                    tensor[0, 0, y, x] = srcBuffer[idx + 2] / 255f; // R
                    tensor[0, 1, y, x] = srcBuffer[idx + 1] / 255f; // G
                    tensor[0, 2, y, x] = srcBuffer[idx + 0] / 255f; // B
                }
            }
            return tensor;
        }
    }

    /// <summary>
    /// Post-processes YOLOv4 outputs. Supports:
    /// - 3 grid outputs [1, H, W, 3, 85] (standard YOLOv4)
    /// - Single [1, N, 85] flattened output
    /// - Two-output boxes+scores format
    /// </summary>
    private static List<DetectionResult> PostProcess(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results,
        float confidenceThreshold)
    {
        var outputs = results.ToList();
        List<DetectionResult> rawDetections;

        // Check if we have the 3-scale grid format (standard YOLOv4)
        if (outputs.Count == 3 && outputs.All(o => o.AsTensor<float>().Dimensions.Length == 5))
        {
            rawDetections = DecodeYoloV4GridOutputs(outputs, confidenceThreshold);
        }
        else if (outputs.Count == 1)
        {
            var dims = outputs[0].AsTensor<float>().Dimensions;
            if (dims.Length == 5)
            {
                // Single 5D output — treat as one grid scale
                rawDetections = DecodeYoloV4GridOutputs(outputs, confidenceThreshold);
            }
            else
            {
                rawDetections = DecodeFlatOutput(outputs[0], confidenceThreshold);
            }
        }
        else
        {
            rawDetections = DecodeFlatMultiOutput(outputs, confidenceThreshold);
        }

        return NonMaxSuppression(rawDetections, iouThreshold: 0.45f);
    }

    /// <summary>
    /// Decodes YOLOv4 multi-scale grid outputs [1, H, W, 3, 85].
    /// The 85 values per anchor: tx, ty, tw, th, objectness, class_0..class_79.
    /// This model already applies sigmoid to objectness and class scores internally.
    /// tx/ty are pre-processed offsets (scale_xy applied), tw/th are log-space anchor multipliers.
    /// </summary>
    private static List<DetectionResult> DecodeYoloV4GridOutputs(
        List<DisposableNamedOnnxValue> outputs, float confidenceThreshold)
    {
        var detections = new List<DetectionResult>();

        // Sort outputs by grid size descending (52, 26, 13) to match anchor order
        var sorted = outputs
            .Select(o => o.AsTensor<float>())
            .OrderByDescending(t => t.Dimensions[1]) // H dimension
            .ToList();

        for (int scaleIdx = 0; scaleIdx < sorted.Count; scaleIdx++)
        {
            var tensor = sorted[scaleIdx];
            var dims = tensor.Dimensions;
            // dims: [batch, gridH, gridW, numAnchors, 5+numClasses]
            int gridH = dims[1];
            int gridW = dims[2];
            int numAnchors = dims[3];
            int entrySize = dims[4];
            int numCls = entrySize - 5;

            var anchors = scaleIdx < Anchors.Length ? Anchors[scaleIdx] : Anchors[0];

            for (int cy = 0; cy < gridH; cy++)
            {
                for (int cx = 0; cx < gridW; cx++)
                {
                    for (int a = 0; a < numAnchors; a++)
                    {
                        // Objectness is already sigmoid-activated by the model
                        float objConf = tensor[0, cy, cx, a, 4];
                        if (objConf < confidenceThreshold) continue;

                        // Find best class (scores already sigmoid-activated)
                        int bestClass = 0;
                        float bestScore = float.MinValue;
                        for (int c = 0; c < numCls; c++)
                        {
                            float score = tensor[0, cy, cx, a, 5 + c];
                            if (score > bestScore) { bestScore = score; bestClass = c; }
                        }

                        float finalConf = objConf * bestScore;
                        if (finalConf < confidenceThreshold) continue;

                        // tx/ty: the model outputs pre-processed offsets
                        // They represent the decoded offset within the cell
                        float tx = tensor[0, cy, cx, a, 0];
                        float ty = tensor[0, cy, cx, a, 1];
                        float tw = tensor[0, cy, cx, a, 2];
                        float th = tensor[0, cy, cx, a, 3];

                        // Convert to normalized center coords
                        float bx = (cx + tx) / gridW;
                        float by = (cy + ty) / gridH;

                        int anchorW = anchors[a * 2];
                        int anchorH = anchors[a * 2 + 1];
                        float bw = MathF.Exp(tw) * anchorW / ModelInputWidth;
                        float bh = MathF.Exp(th) * anchorH / ModelInputHeight;

                        // Clamp box dimensions to prevent overflow from exp()
                        bw = Math.Min(bw, 2.0f);
                        bh = Math.Min(bh, 2.0f);

                        detections.Add(new DetectionResult
                        {
                            Label = CocoLabels.GetLabel(bestClass),
                            Confidence = finalConf,
                            X = Math.Clamp(bx - bw / 2f, 0, 1),
                            Y = Math.Clamp(by - bh / 2f, 0, 1),
                            Width = Math.Clamp(bw, 0, 1),
                            Height = Math.Clamp(bh, 0, 1)
                        });
                    }
                }
            }
        }

        return detections;
    }

    /// <summary>
    /// Decodes a flat [1, N, 85] output (cx, cy, w, h, obj, classes...).
    /// </summary>
    private static List<DetectionResult> DecodeFlatOutput(
        DisposableNamedOnnxValue output, float confidenceThreshold)
    {
        var tensor = output.AsTensor<float>();
        var dims = tensor.Dimensions;
        int numDetections = dims[1];
        int entrySize = dims[2];
        int numCls = entrySize - 5;

        var detections = new List<DetectionResult>();

        for (int i = 0; i < numDetections; i++)
        {
            float objConf = Sigmoid(tensor[0, i, 4]);
            if (objConf < confidenceThreshold) continue;

            int bestClass = 0;
            float bestScore = float.MinValue;
            for (int c = 0; c < numCls; c++)
            {
                float score = tensor[0, i, 5 + c];
                if (score > bestScore) { bestScore = score; bestClass = c; }
            }

            float classProb = Sigmoid(bestScore);
            float finalConf = objConf * classProb;
            if (finalConf < confidenceThreshold) continue;

            float cx = tensor[0, i, 0] / ModelInputWidth;
            float cy = tensor[0, i, 1] / ModelInputHeight;
            float w = tensor[0, i, 2] / ModelInputWidth;
            float h = tensor[0, i, 3] / ModelInputHeight;

            detections.Add(new DetectionResult
            {
                Label = CocoLabels.GetLabel(bestClass),
                Confidence = finalConf,
                X = Math.Clamp(cx - w / 2f, 0, 1),
                Y = Math.Clamp(cy - h / 2f, 0, 1),
                Width = Math.Clamp(w, 0, 1),
                Height = Math.Clamp(h, 0, 1)
            });
        }

        return detections;
    }

    /// <summary>
    /// Decodes multi-output format with separate boxes [1,N,4] and scores [1,N,C] tensors.
    /// </summary>
    private static List<DetectionResult> DecodeFlatMultiOutput(
        List<DisposableNamedOnnxValue> outputs, float confidenceThreshold)
    {
        var detections = new List<DetectionResult>();
        DisposableNamedOnnxValue? boxOutput = null;
        DisposableNamedOnnxValue? scoreOutput = null;

        foreach (var o in outputs)
        {
            var dims = o.AsTensor<float>().Dimensions;
            if (dims.Length >= 2)
            {
                int lastDim = dims[^1];
                if (lastDim == 4) boxOutput = o;
                else if (lastDim >= NumClasses) scoreOutput = o;
            }
        }

        if (boxOutput == null || scoreOutput == null)
            return detections;

        var boxes = boxOutput.AsTensor<float>();
        var scores = scoreOutput.AsTensor<float>();
        int n = boxes.Dimensions[1];
        int numCls = scores.Dimensions[^1];

        for (int i = 0; i < n; i++)
        {
            int bestClass = 0;
            float bestScore = float.MinValue;
            for (int c = 0; c < numCls; c++)
            {
                float s = scores.Dimensions.Length == 3 ? scores[0, i, c] : scores[i, c];
                if (s > bestScore) { bestScore = s; bestClass = c; }
            }

            if (bestScore < confidenceThreshold) continue;

            float y1 = boxes.Dimensions.Length == 3 ? boxes[0, i, 0] : boxes[i, 0];
            float x1 = boxes.Dimensions.Length == 3 ? boxes[0, i, 1] : boxes[i, 1];
            float y2 = boxes.Dimensions.Length == 3 ? boxes[0, i, 2] : boxes[i, 2];
            float x2 = boxes.Dimensions.Length == 3 ? boxes[0, i, 3] : boxes[i, 3];

            if (x2 > 2f) { x1 /= ModelInputWidth; x2 /= ModelInputWidth; }
            if (y2 > 2f) { y1 /= ModelInputHeight; y2 /= ModelInputHeight; }

            detections.Add(new DetectionResult
            {
                Label = CocoLabels.GetLabel(bestClass),
                Confidence = bestScore,
                X = Math.Max(0, x1),
                Y = Math.Max(0, y1),
                Width = Math.Min(1, x2 - x1),
                Height = Math.Min(1, y2 - y1)
            });
        }

        return detections;
    }

    private static List<DetectionResult> NonMaxSuppression(
        List<DetectionResult> detections, float iouThreshold)
    {
        var grouped = detections
            .OrderByDescending(d => d.Confidence)
            .GroupBy(d => d.Label);

        var results = new List<DetectionResult>();

        foreach (var group in grouped)
        {
            var candidates = group.ToList();
            var keep = new List<DetectionResult>();

            while (candidates.Count > 0)
            {
                var best = candidates[0];
                keep.Add(best);
                candidates.RemoveAt(0);
                candidates.RemoveAll(c => ComputeIoU(best, c) > iouThreshold);
            }

            results.AddRange(keep);
        }

        return results;
    }

    private static float ComputeIoU(DetectionResult a, DetectionResult b)
    {
        float x1 = Math.Max(a.X, b.X);
        float y1 = Math.Max(a.Y, b.Y);
        float x2 = Math.Min(a.X + a.Width, b.X + b.Width);
        float y2 = Math.Min(a.Y + a.Height, b.Y + b.Height);

        float intersection = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
        float areaA = a.Width * a.Height;
        float areaB = b.Width * b.Height;
        float union = areaA + areaB - intersection;

        return union > 0 ? intersection / union : 0;
    }

    internal static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _session?.Dispose();
    }
}

/// <summary>
/// COCO dataset class labels (80 classes).
/// </summary>
internal static class CocoLabels
{
    private static readonly string[] Labels =
    [
        "person", "bicycle", "car", "motorbike", "aeroplane",
        "bus", "train", "truck", "boat", "traffic light",
        "fire hydrant", "stop sign", "parking meter", "bench", "bird",
        "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon",
        "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut",
        "cake", "chair", "sofa", "pottedplant", "bed",
        "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock",
        "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    ];

    public static string GetLabel(int index) =>
        index >= 0 && index < Labels.Length ? Labels[index] : $"class_{index}";
}
