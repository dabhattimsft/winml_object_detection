namespace WinMLObjectDetection.Models;

public sealed class DetectionResult
{
    public required string Label { get; init; }
    public float Confidence { get; init; }
    public float X { get; init; }      // top-left X (0..1 normalized)
    public float Y { get; init; }      // top-left Y (0..1 normalized)
    public float Width { get; init; }   // box width  (0..1 normalized)
    public float Height { get; init; }  // box height (0..1 normalized)

    public override string ToString() =>
        $"{Label} ({Confidence:P0})";
}
