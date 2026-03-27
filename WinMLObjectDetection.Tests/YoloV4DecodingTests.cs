using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using WinMLObjectDetection.Services;

namespace WinMLObjectDetection.Tests;

[TestClass]
public class YoloV4DecodingTests
{
    private static readonly string ModelPath = FindModelPath();

    private static string FindModelPath()
    {
        var dir = AppContext.BaseDirectory;
        for (int i = 0; i < 6; i++)
        {
            var candidate = Path.Combine(dir, "Models", "yolov4.onnx");
            if (File.Exists(candidate)) return candidate;
            dir = Path.GetDirectoryName(dir) ?? dir;
        }
        return @"C:\Source\WinMLObjectDetection\Models\yolov4.onnx";
    }

    private static bool ModelExists => File.Exists(ModelPath);

    [TestMethod]
    public void RawOutputValues_DetermineIfSigmoidApplied()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found.");

        using var session = new InferenceSession(ModelPath);

        // Create a non-trivial input (gray image with some variation)
        var dims = session.InputMetadata.First().Value.Dimensions;
        var inputSize = dims.Aggregate(1, (a, b) => a * Math.Max(b, 1));
        var inputData = new float[inputSize];

        // Fill with 0.5 (gray image)
        Array.Fill(inputData, 0.5f);

        var inputTensor = new DenseTensor<float>(inputData, dims.Select(d => Math.Max(d, 1)).ToArray());
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(session.InputMetadata.First().Key, inputTensor)
        };

        using var results = session.Run(inputs);

        foreach (var output in results)
        {
            var tensor = output.AsTensor<float>();
            var tdims = tensor.Dimensions;
            int gridH = tdims[1];
            int gridW = tdims[2];

            // Sample objectness values (index 4) and check their range
            float minObj = float.MaxValue, maxObj = float.MinValue;
            float minXY = float.MaxValue, maxXY = float.MinValue;
            float minWH = float.MaxValue, maxWH = float.MinValue;
            int countObj01 = 0, countObjOutside = 0;

            for (int y = 0; y < gridH; y++)
            {
                for (int x = 0; x < gridW; x++)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        float tx = tensor[0, y, x, a, 0];
                        float ty = tensor[0, y, x, a, 1];
                        float tw = tensor[0, y, x, a, 2];
                        float th = tensor[0, y, x, a, 3];
                        float obj = tensor[0, y, x, a, 4];

                        minObj = Math.Min(minObj, obj);
                        maxObj = Math.Max(maxObj, obj);
                        minXY = Math.Min(minXY, Math.Min(tx, ty));
                        maxXY = Math.Max(maxXY, Math.Max(tx, ty));
                        minWH = Math.Min(minWH, Math.Min(tw, th));
                        maxWH = Math.Max(maxWH, Math.Max(tw, th));

                        if (obj >= 0 && obj <= 1) countObj01++;
                        else countObjOutside++;
                    }
                }
            }

            int total = gridH * gridW * 3;
            bool looksLikeSigmoidApplied = countObjOutside == 0 && maxObj <= 1.0f;

            Console.WriteLine($"=== {output.Name} (grid {gridH}x{gridW}) ===");
            Console.WriteLine($"  tx/ty range: [{minXY:F4}, {maxXY:F4}]");
            Console.WriteLine($"  tw/th range: [{minWH:F4}, {maxWH:F4}]");
            Console.WriteLine($"  obj   range: [{minObj:F4}, {maxObj:F4}]");
            Console.WriteLine($"  obj in [0,1]: {countObj01}/{total}, outside: {countObjOutside}");
            Console.WriteLine($"  Sigmoid already applied to obj? {looksLikeSigmoidApplied}");

            // Also check class scores
            float minCls = float.MaxValue, maxCls = float.MinValue;
            for (int y = 0; y < Math.Min(gridH, 5); y++)
            {
                for (int x = 0; x < Math.Min(gridW, 5); x++)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        for (int c = 0; c < 80; c++)
                        {
                            float s = tensor[0, y, x, a, 5 + c];
                            minCls = Math.Min(minCls, s);
                            maxCls = Math.Max(maxCls, s);
                        }
                    }
                }
            }
            Console.WriteLine($"  class scores range (sample): [{minCls:F4}, {maxCls:F4}]");
            Console.WriteLine($"  Class sigmoid applied? {maxCls <= 1.0f && minCls >= 0.0f}");
        }
    }

    [TestMethod]
    public void DetectFromTensor_WithGrayImage_ProducesResults()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found.");

        using var service = new ObjectDetectionService();
        service.LoadModel(ModelPath, "CPU");

        // Create a gray 416x416 BGRA image in memory
        int w = 416, h = 416;
        var pixels = new byte[w * h * 4];
        for (int i = 0; i < pixels.Length; i += 4)
        {
            pixels[i + 0] = 128; // B
            pixels[i + 1] = 128; // G
            pixels[i + 2] = 128; // R
            pixels[i + 3] = 255; // A
        }

        var tensor = service.CreateTensorFromPixels(pixels, w, h);
        var detections = service.RunInference(tensor, 0.3f);

        Console.WriteLine($"Detections on gray image: {detections.Count}");
        foreach (var d in detections.Take(10))
        {
            Console.WriteLine($"  {d.Label}: {d.Confidence:F3} at ({d.X:F2},{d.Y:F2}) {d.Width:F2}x{d.Height:F2}");
        }

        // A gray image might not have strong detections, that's OK
        // Main assertion: the pipeline completed without throwing
        Assert.IsTrue(service.LastInferenceTimeMs > 0, "Inference should have measurable time");
    }

    [TestMethod]
    public void BuildTensor_NHWC_HasCorrectShape()
    {
        int w = 100, h = 80;
        var pixels = new byte[w * h * 4];
        var tensor = ObjectDetectionService.BuildTensor(pixels, w, h, nhwc: true);

        Assert.AreEqual(4, tensor.Dimensions.Length);
        Assert.AreEqual(1, tensor.Dimensions[0]);
        Assert.AreEqual(416, tensor.Dimensions[1]);
        Assert.AreEqual(416, tensor.Dimensions[2]);
        Assert.AreEqual(3, tensor.Dimensions[3]);
    }

    [TestMethod]
    public void BuildTensor_NCHW_HasCorrectShape()
    {
        int w = 100, h = 80;
        var pixels = new byte[w * h * 4];
        var tensor = ObjectDetectionService.BuildTensor(pixels, w, h, nhwc: false);

        Assert.AreEqual(4, tensor.Dimensions.Length);
        Assert.AreEqual(1, tensor.Dimensions[0]);
        Assert.AreEqual(3, tensor.Dimensions[1]);
        Assert.AreEqual(416, tensor.Dimensions[2]);
        Assert.AreEqual(416, tensor.Dimensions[3]);
    }

    [TestMethod]
    public void BuildTensor_PixelValues_AreNormalized()
    {
        // White pixel: BGRA 255,255,255,255
        int w = 1, h = 1;
        var pixels = new byte[] { 255, 255, 255, 255 };

        var tensor = ObjectDetectionService.BuildTensor(pixels, w, h, nhwc: true);

        // All channels should be 1.0 (since we scale by /255f)
        // Due to resize filling 416x416 from 1x1, all positions should be 1.0
        Assert.AreEqual(1.0f, tensor[0, 0, 0, 0], 0.01f, "R should be ~1.0");
        Assert.AreEqual(1.0f, tensor[0, 0, 0, 1], 0.01f, "G should be ~1.0");
        Assert.AreEqual(1.0f, tensor[0, 0, 0, 2], 0.01f, "B should be ~1.0");
    }
}
