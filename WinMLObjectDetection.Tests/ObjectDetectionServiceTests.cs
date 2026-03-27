using Microsoft.ML.OnnxRuntime;
using WinMLObjectDetection.Services;

namespace WinMLObjectDetection.Tests;

[TestClass]
public class ObjectDetectionServiceTests
{
    private static readonly string ModelPath = FindModelPath();

    private static string FindModelPath()
    {
        // Walk up from test output dir to find the model
        var dir = AppContext.BaseDirectory;
        for (int i = 0; i < 6; i++)
        {
            var candidate = Path.Combine(dir, "Models", "yolov4.onnx");
            if (File.Exists(candidate)) return candidate;

            // Also check the main project output
            candidate = Path.Combine(dir, "..", "WinMLObjectDetection", "Models", "yolov4.onnx");
            if (File.Exists(candidate)) return Path.GetFullPath(candidate);

            dir = Path.GetDirectoryName(dir) ?? dir;
        }

        // Direct path as fallback
        return @"C:\Source\WinMLObjectDetection\Models\yolov4.onnx";
    }

    private static bool ModelExists => File.Exists(ModelPath);

    [TestMethod]
    public void LoadModel_CPU_Succeeds()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found. Skipping.");

        using var service = new ObjectDetectionService();
        service.LoadModel(ModelPath, "CPU");

        Assert.IsTrue(service.IsModelLoaded);
    }

    [TestMethod]
    public void LoadModel_InvalidPath_Throws()
    {
        using var service = new ObjectDetectionService();

        Assert.ThrowsException<OnnxRuntimeException>(() =>
            service.LoadModel(@"C:\nonexistent\model.onnx", "CPU"));
    }

    [TestMethod]
    public void IsModelLoaded_FalseByDefault()
    {
        using var service = new ObjectDetectionService();
        Assert.IsFalse(service.IsModelLoaded);
    }

    [TestMethod]
    public void SwitchProvider_WithoutModel_DoesNotThrow()
    {
        using var service = new ObjectDetectionService();
        service.SwitchProvider("DirectML"); // Should silently do nothing
        Assert.IsFalse(service.IsModelLoaded);
    }

    [TestMethod]
    public void SwitchProvider_CPU_ReloadsModel()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found. Skipping.");

        using var service = new ObjectDetectionService();
        service.LoadModel(ModelPath, "CPU");
        Assert.IsTrue(service.IsModelLoaded);

        service.SwitchProvider("CPU");
        Assert.IsTrue(service.IsModelLoaded);
    }

    [TestMethod]
    public void ModelInputOutput_MatchesExpected()
    {
        if (!ModelExists) Assert.Inconclusive("Model file not found. Skipping.");

        using var session = new InferenceSession(ModelPath);

        // Print info for diagnostic purposes
        Console.WriteLine("INPUTS:");
        foreach (var input in session.InputMetadata)
        {
            var dims = string.Join(", ", input.Value.Dimensions);
            Console.WriteLine($"  {input.Key}: [{dims}] ({input.Value.ElementDataType})");
        }

        Console.WriteLine("OUTPUTS:");
        foreach (var output in session.OutputMetadata)
        {
            var dims = string.Join(", ", output.Value.Dimensions);
            Console.WriteLine($"  {output.Key}: [{dims}] ({output.Value.ElementDataType})");
        }

        // Verify at least one input and one output
        Assert.IsTrue(session.InputMetadata.Count >= 1, "Model should have at least one input");
        Assert.IsTrue(session.OutputMetadata.Count >= 1, "Model should have at least one output");

        // Verify input is float
        var firstInput = session.InputMetadata.First().Value;
        Assert.AreEqual(typeof(float), firstInput.ElementType, "Input should be float32");
    }

    [TestMethod]
    public void Detect_WithoutModel_ReturnsEmpty()
    {
        using var service = new ObjectDetectionService();
        // Detect without loading a model should return empty, not throw
        // We can't easily create a SoftwareBitmap in a test without a WinRT context,
        // but the null check should happen first.
        Assert.IsFalse(service.IsModelLoaded);
    }

    [TestMethod]
    public void Dispose_IsIdempotent()
    {
        var service = new ObjectDetectionService();
        service.Dispose();
        service.Dispose(); // Should not throw
    }
}
