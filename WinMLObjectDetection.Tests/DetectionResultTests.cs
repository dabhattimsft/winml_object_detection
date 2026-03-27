using WinMLObjectDetection.Models;

namespace WinMLObjectDetection.Tests;

[TestClass]
public class DetectionResultTests
{
    [TestMethod]
    public void ToString_FormatsCorrectly()
    {
        var result = new DetectionResult
        {
            Label = "person",
            Confidence = 0.95f,
            X = 0.1f,
            Y = 0.2f,
            Width = 0.3f,
            Height = 0.4f
        };

        var str = result.ToString();
        Assert.IsTrue(str.Contains("person"), "Should contain label");
        Assert.IsTrue(str.Contains("95"), "Should contain confidence percentage");
    }

    [TestMethod]
    public void Properties_RetainValues()
    {
        var result = new DetectionResult
        {
            Label = "car",
            Confidence = 0.85f,
            X = 0.1f,
            Y = 0.2f,
            Width = 0.5f,
            Height = 0.6f
        };

        Assert.AreEqual("car", result.Label);
        Assert.AreEqual(0.85f, result.Confidence, 0.001f);
        Assert.AreEqual(0.1f, result.X, 0.001f);
        Assert.AreEqual(0.2f, result.Y, 0.001f);
        Assert.AreEqual(0.5f, result.Width, 0.001f);
        Assert.AreEqual(0.6f, result.Height, 0.001f);
    }
}
