using WinMLObjectDetection.Services;

namespace WinMLObjectDetection.Tests;

[TestClass]
public class CocoLabelsTests
{
    [TestMethod]
    public void GetLabel_ValidIndex_ReturnsCorrectLabel()
    {
        Assert.AreEqual("person", CocoLabels.GetLabel(0));
        Assert.AreEqual("bicycle", CocoLabels.GetLabel(1));
        Assert.AreEqual("car", CocoLabels.GetLabel(2));
        Assert.AreEqual("toothbrush", CocoLabels.GetLabel(79));
    }

    [TestMethod]
    public void GetLabel_NegativeIndex_ReturnsFallback()
    {
        var label = CocoLabels.GetLabel(-1);
        Assert.IsTrue(label.StartsWith("class_"));
    }

    [TestMethod]
    public void GetLabel_OutOfRangeIndex_ReturnsFallback()
    {
        var label = CocoLabels.GetLabel(80);
        Assert.AreEqual("class_80", label);
    }

    [TestMethod]
    public void GetLabel_AllIndicesValid()
    {
        // All 80 COCO classes should return non-empty labels
        for (int i = 0; i < 80; i++)
        {
            var label = CocoLabels.GetLabel(i);
            Assert.IsFalse(string.IsNullOrEmpty(label), $"Label for index {i} should not be empty");
            Assert.IsFalse(label.StartsWith("class_"), $"Index {i} should have a named label, got: {label}");
        }
    }
}
