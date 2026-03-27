# WinML Object Detection

Real-time object detection using WinUI 3, Windows ML, and ONNX Runtime with a YOLOv4 model.

## Requirements

- Windows 10 22H2+ or Windows 11
- .NET 8.0 SDK
- Windows App SDK 1.8.6
- A webcam
- A YOLOv4 ONNX model file

## Getting a YOLOv4 ONNX Model

Download a YOLOv4 or YOLOv4-tiny ONNX model. The app expects:

- **Input**: `[1, 3, 416, 416]` NCHW float32 tensor (RGB, 0-1 normalized)
- **Output format A**: Single tensor `[1, N, 85]` — each row is `[cx, cy, w, h, obj_conf, class_0..class_79]`
- **Output format B**: Two tensors — boxes `[1, N, 4]` and scores `[1, N, 80]`

You can obtain a compatible model from:
- [ONNX Model Zoo (YOLOv4)](https://github.com/onnx/models/tree/main/validated/vision/object_detection_segmentation/yolov4)
- Export from Ultralytics or Darknet with `--dynamic` flag

Place the `.onnx` file anywhere and load it via the "Load ONNX Model..." button.

## Build and Run

```bash
dotnet build
dotnet run
```

## Features

- **Real-time webcam preview** with frame capture via MediaCapture
- **YOLOv4 object detection** with bounding boxes and class labels
- **FPS and inference time** display
- **CPU / GPU (DirectML)** execution provider switching
- **Confidence threshold** slider
- **Screenshot** capture with detection overlay burned into the image
- **Windows ML provider registration** via `ExecutionProviderCatalog.EnsureAndRegisterCertifiedAsync()`

## Architecture

| File | Purpose |
|------|---------|
| `App.xaml.cs` | ML provider registration on startup |
| `MainWindow.xaml` | UI layout: preview, overlay canvas, controls |
| `MainWindow.xaml.cs` | Orchestrates camera → detection → rendering pipeline |
| `Services/CameraService.cs` | MediaCapture + MediaFrameReader management |
| `Services/ObjectDetectionService.cs` | ONNX model loading, inference, YOLOv4 post-processing |
| `Models/DetectionResult.cs` | Detection data (label, confidence, bounding box) |
