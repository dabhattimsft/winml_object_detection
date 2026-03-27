# WinML Object Detection — Development Log

## Project Overview

A WinUI 3 (Windows App SDK 1.8.x) desktop application that performs **real-time object detection** using a YOLOv4 ONNX model via ONNX Runtime (DirectML). The app captures webcam frames, runs inference, and overlays bounding boxes on detected objects.

### Features
- Live webcam preview via `MediaCapture` + `MediaFrameReader`
- YOLOv4 ONNX model inference (CPU or DirectML GPU)
- Real-time bounding box overlay on a `Canvas`
- FPS display and performance stats
- Confidence threshold slider
- Screenshot with burned-in detection boxes (saved as PNG)
- Camera selection combo box

### Tech Stack
- **Framework:** WinUI 3 / Windows App SDK 1.8.x
- **Runtime:** .NET 8.0, TFM `net8.0-windows10.0.22621.0`
- **Inference:** `Microsoft.ML.OnnxRuntime.DirectML`
- **Camera:** `MediaCapture` + `MediaFrameReader` (Bgra8)
- **Model:** YOLOv4 ONNX (`Models\yolov4.onnx`, ~245 MB)
- **Tests:** MSTest 3.x (24 tests, linked source files)

---

## Development Timeline

### Phase 1 — Project Scaffolding
Created the full project structure from scratch:

| File | Purpose |
|------|---------|
| `WinMLObjectDetection.csproj` | Project file (unpackaged, WinExe) |
| `App.xaml` / `App.xaml.cs` | Application entry point |
| `MainWindow.xaml` / `MainWindow.xaml.cs` | UI + orchestration |
| `Services/ObjectDetectionService.cs` | Model loading, preprocessing, inference, YOLOv4 post-processing |
| `Services/CameraService.cs` | MediaCapture + MediaFrameReader management |
| `Models/DetectionResult.cs` | Detection result data model |

### Phase 2 — Build Fixes
- Fixed package version wildcards
- Added `Microsoft.ML.OnnxRuntime.DirectML` package
- Removed unavailable `ExecutionProviderCatalog` API calls
- Fixed `Window.Loaded` event (doesn't exist in WinUI 3)

### Phase 3 — Blank Camera Preview
**Problem:** Camera preview was blank after launch.  
**Root cause:** `Content` was null in constructor so `Loaded` handler never attached; preview only updated during detection.  
**Fix:** Replaced `Loaded` event with `Activated` event. Added a separate `_previewTimer` (33ms) that always runs for live preview, independent of the `_inferenceTimer` (100ms) that only runs when detection is toggled on.

### Phase 4 — Preview Freeze When Detection On
**Problem:** Preview froze when the detection toggle was enabled.  
**Root cause:** Preview rendering and inference were coupled — inference blocked the preview timer.  
**Fix:** Decoupled preview and inference into separate timers with an `_inferenceRunning` guard to prevent overlapping inference calls.

### Phase 5 — Model Format Discovery
**Problem:** Initial code assumed NCHW input format, but YOLOv4 model uses NHWC.  
**Discovery via tests:**
- Input: `[1, 416, 416, 3]` (NHWC, float32)
- Output: Three 5D grid tensors:
  - `[1, 52, 52, 3, 85]` (scale 0, stride 8)
  - `[1, 26, 26, 3, 85]` (scale 1, stride 16)
  - `[1, 13, 13, 3, 85]` (scale 2, stride 32)
- Sigmoid is **already applied** internally by the model to objectness and class scores

**Fix:** Rewrote `ObjectDetectionService` with correct NHWC input preprocessing and 3-scale grid decoding with proper YOLOv4 anchors:
- Scale 0 (52×52): `[12,16], [19,36], [40,28]`
- Scale 1 (26×26): `[36,75], [76,55], [72,146]`
- Scale 2 (13×13): `[142,110], [192,243], [459,401]`

### Phase 6 — FPS 0 / No Detections
**Problem:** FPS showed 0 and no detections appeared.  
**Root causes:**
1. `SoftwareBitmap` cross-thread access crash was silently caught — pixel extraction ran on a background thread but the bitmap was owned by the UI thread.
2. Double-sigmoid on model outputs that already had sigmoid applied.

**Fix:**
1. Extract pixels on the UI thread via `ObjectDetectionService.ExtractPixels()`, then pass raw byte array to `Task.Run` for tensor building + inference.
2. Removed the redundant sigmoid application from post-processing.

### Phase 7 — COM Interop Cast Error (Final Fix)
**Problem:** `System.InvalidCastException: Invalid cast from IInspectable to IMemoryBuffer` at runtime.  
**Root cause:** The `[ComImport]` COM interop interface `IMemoryBufferByteAccess` (GUID `5b0d3235-4dba-4d44-865e-8f1d0e4fd04d`) doesn't work in .NET 8 with CsWinRT.

**Fix:** Replaced all 4 usages of the COM cast with `SoftwareBitmap.CopyToBuffer` / `CopyFromBuffer` + `DataReader` / `DataWriter` APIs:

| Location | Method | Change |
|----------|--------|--------|
| `ObjectDetectionService.cs` | `ExtractPixels()` | `CopyToBuffer` + `DataReader.FromBuffer` |
| `ObjectDetectionService.cs` | `PreprocessBitmap()` | `CopyToBuffer` + `DataReader.FromBuffer` |
| `MainWindow.xaml.cs` | `SaveFrameWithDetectionsAsync()` (read) | `CopyToBuffer` + `DataReader.FromBuffer` |
| `MainWindow.xaml.cs` | `SaveFrameWithDetectionsAsync()` (write) | `DataWriter.WriteBytes` + `CopyFromBuffer` |

**Cleanup:**
- Deleted `Services/IMemoryBufferByteAccess.cs`
- Removed `AllowUnsafeBlocks` from both `.csproj` files
- Removed `using System.Runtime.InteropServices` from files that no longer need it
- Removed linked file reference from test project

---

## Test Suite

24 tests across 5 test files, all passing:

| Test File | Tests | Coverage |
|-----------|-------|----------|
| `DetectionResultTests.cs` | Detection result model validation |
| `CocoLabelsTests.cs` | COCO 80-class label array |
| `ObjectDetectionServiceTests.cs` | Model loading, input/output validation |
| `ModelInferenceTests.cs` | End-to-end inference with real model |
| `YoloV4DecodingTests.cs` | Tensor shapes, sigmoid values, pixel normalization, NMS, anchor decoding |

Tests use **linked source files** (not project reference) to avoid WinUI test host dependency issues.

---

## Key Lessons Learned

1. **WinUI 3 has no `Window.Loaded` event** — use `Activated` instead.
2. **`SoftwareBitmap` is thread-affine** — pixel extraction must happen on the owning thread.
3. **`[ComImport]` COM interop breaks in .NET 8 CsWinRT** — use `CopyToBuffer`/`CopyFromBuffer` instead of `IMemoryBufferByteAccess`.
4. **YOLOv4 ONNX models may pre-apply sigmoid** — always inspect model outputs before adding activation functions.
5. **MSTest + WinUI 3** — link source files instead of project references to avoid test host issues.
