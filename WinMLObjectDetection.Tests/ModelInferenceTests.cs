using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using WinMLObjectDetection.Services;

namespace WinMLObjectDetection.Tests;

[TestClass]
public class ModelInferenceTests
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
    public void Inference_WithSyntheticInput_ProducesOutput()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found.");

        using var session = new InferenceSession(ModelPath);

        var inputMeta = session.InputMetadata.First();
        var dims = inputMeta.Value.Dimensions;
        Console.WriteLine($"Input: {inputMeta.Key} [{string.Join(", ", dims)}]");

        var inputSize = dims.Aggregate(1, (a, b) => a * Math.Max(b, 1));
        var inputData = new float[inputSize];
        var inputTensor = new DenseTensor<float>(inputData, dims.Select(d => Math.Max(d, 1)).ToArray());

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputMeta.Key, inputTensor)
        };

        using var results = session.Run(inputs);

        Assert.IsTrue(results.Count > 0, "Should produce at least one output");

        foreach (var output in results)
        {
            var tensor = output.AsTensor<float>();
            var outDims = string.Join(", ", Enumerable.Range(0, tensor.Dimensions.Length)
                .Select(i => tensor.Dimensions[i]));
            Console.WriteLine($"Output: {output.Name} [{outDims}] (rank {tensor.Dimensions.Length})");
        }
    }

    [TestMethod]
    public void Inference_OutputDimensions_AreReasonable()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found.");

        using var session = new InferenceSession(ModelPath);

        var inputMeta = session.InputMetadata.First();
        var dims = inputMeta.Value.Dimensions;

        var inputData = new float[dims.Aggregate(1, (a, b) => a * Math.Max(b, 1))];
        var inputTensor = new DenseTensor<float>(inputData, dims.Select(d => Math.Max(d, 1)).ToArray());

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputMeta.Key, inputTensor)
        };

        using var results = session.Run(inputs);

        foreach (var output in results)
        {
            var tensor = output.AsTensor<float>();
            var lastDim = tensor.Dimensions[tensor.Dimensions.Length - 1];
            Console.WriteLine($"{output.Name}: last_dim={lastDim}");

            Assert.IsTrue(lastDim >= 4,
                $"Output {output.Name} last dimension ({lastDim}) should be >= 4");
        }
    }

    [TestMethod]
    public void Inference_YoloV4GridOutputs_Have3Scales()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found.");

        using var session = new InferenceSession(ModelPath);

        // Verify output count and rank
        Assert.AreEqual(3, session.OutputMetadata.Count, "YOLOv4 should have 3 output scales");

        foreach (var output in session.OutputMetadata)
        {
            var dims = output.Value.Dimensions;
            Console.WriteLine($"{output.Key}: rank={dims.Length} dims=[{string.Join(",", dims)}]");
            Assert.AreEqual(5, dims.Length, $"Output {output.Key} should be rank-5 [batch,H,W,anchors,85]");
            Assert.AreEqual(85, dims[^1], "Last dim should be 85 (4 box + 1 obj + 80 classes)");
        }
    }

    [TestMethod]
    public void Sigmoid_ProducesCorrectValues()
    {
        Assert.AreEqual(0.5f, ObjectDetectionService.Sigmoid(0f), 0.001f);
        Assert.IsTrue(ObjectDetectionService.Sigmoid(10f) > 0.999f);
        Assert.IsTrue(ObjectDetectionService.Sigmoid(-10f) < 0.001f);
    }

    [TestMethod]
    public void InputFormat_IsNHWC()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found.");

        using var session = new InferenceSession(ModelPath);
        var dims = session.InputMetadata.First().Value.Dimensions;

        // YOLOv4 from ONNX model zoo uses NHWC: [batch, 416, 416, 3]
        Assert.AreEqual(4, dims.Length);
        Assert.AreEqual(3, dims[^1], "Last dimension should be 3 (channels) for NHWC format");
        Assert.AreEqual(416, dims[1], "Height should be 416");
        Assert.AreEqual(416, dims[2], "Width should be 416");
    }
}
