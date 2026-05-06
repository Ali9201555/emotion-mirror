# EmotionMirror

Real-time facial emotion classifier for Windows. Native C# WPF app, two-stage
ML pipeline running 100% on-device.

- **Stage 1** — Haar-cascade face detector (OpenCV, via OpenCvSharp4)
- **Stage 2** — Microsoft **FER+** convolutional net (ONNX, via Microsoft.ML.OnnxRuntime)
- **Output** — eight emotions: neutral, happiness, surprise, sadness, anger, disgust, fear, contempt

The face is detected, the largest crop is greyscaled and resized to 64×64, fed
to FER+, and the softmax over 8 logits drives the live UI.

## UI

- Glass-card dark dashboard, gradient backdrop
- Webcam feed with the detected face boxed and labelled
- Big dominant-emotion display (color-tinted per emotion)
- Animated bars for all 8 emotions, updating live
- FPS / resolution chips, status pill

## Run

Requires **.NET 8 SDK** (or newer) and a webcam.

```bash
dotnet run -c Release
```

First launch downloads the FER+ ONNX (~35 MB) and the Haar cascade XML into
`bin/Release/net8.0-windows/Models/`. Cached locally afterwards.

## Files

- [`EmotionMirror.csproj`](EmotionMirror.csproj) — packages: OpenCvSharp4.Windows, OpenCvSharp4.WpfExtensions, Microsoft.ML.OnnxRuntime
- [`App.xaml`](App.xaml) / [`App.xaml.cs`](App.xaml.cs) — application entry
- [`MainWindow.xaml`](MainWindow.xaml) / [`MainWindow.xaml.cs`](MainWindow.xaml.cs) — UI + capture loop on a background `Task`, marshalled to UI via `Dispatcher.BeginInvoke`
- [`EmotionPipeline.cs`](EmotionPipeline.cs) — face detect → tensor build → ONNX inference → softmax
- [`ModelManager.cs`](ModelManager.cs) — first-run model download

## Credits

- **FER+** model: Barsoum et al., *Training Deep Networks for Facial Expression
  Recognition with Crowd-Sourced Label Distribution* (Microsoft Research). Hosted in
  the [ONNX Model Zoo](https://github.com/onnx/models).
- Face detector: classic OpenCV Haar cascade `haarcascade_frontalface_default.xml`.
