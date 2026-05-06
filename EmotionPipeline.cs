using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace EmotionMirror;

public sealed record EmotionResult(Rect Face, float[] Probabilities);

public sealed class EmotionPipeline : IDisposable
{
    public static readonly string[] Labels =
        { "neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt" };

    private readonly CascadeClassifier _faceDetector;
    private readonly InferenceSession _emotionModel;
    private readonly string _inputName;

    public EmotionPipeline(string cascadePath, string modelPath)
    {
        _faceDetector = new CascadeClassifier(cascadePath);

        var opts = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
        _emotionModel = new InferenceSession(modelPath, opts);
        _inputName = _emotionModel.InputMetadata.Keys.First();
    }

    public EmotionResult? Process(Mat bgrFrame)
    {
        using var gray = new Mat();
        Cv2.CvtColor(bgrFrame, gray, ColorConversionCodes.BGR2GRAY);
        Cv2.EqualizeHist(gray, gray);

        var faces = _faceDetector.DetectMultiScale(
            gray,
            scaleFactor: 1.2,
            minNeighbors: 5,
            flags: HaarDetectionTypes.ScaleImage,
            minSize: new Size(80, 80));

        if (faces.Length == 0) return null;

        // Pick the largest detected face.
        var face = faces.OrderByDescending(r => r.Width * r.Height).First();
        face = ClampRect(face, gray.Width, gray.Height);

        using var crop = new Mat(gray, face);
        using var resized = new Mat();
        Cv2.Resize(crop, resized, new Size(64, 64));

        // FER+ expects float32 [1, 1, 64, 64], pixel values 0..255.
        var input = new DenseTensor<float>(new[] { 1, 1, 64, 64 });
        var indexer = resized.GetGenericIndexer<byte>();
        for (int y = 0; y < 64; y++)
            for (int x = 0; x < 64; x++)
                input[0, 0, y, x] = indexer[y, x];

        using var result = _emotionModel.Run(
            new[] { NamedOnnxValue.CreateFromTensor(_inputName, input) });

        var logits = result.First().AsEnumerable<float>().ToArray();
        return new EmotionResult(face, Softmax(logits));
    }

    private static float[] Softmax(float[] logits)
    {
        float max = logits.Max();
        var exps = new float[logits.Length];
        float sum = 0f;
        for (int i = 0; i < logits.Length; i++)
        {
            exps[i] = MathF.Exp(logits[i] - max);
            sum += exps[i];
        }
        for (int i = 0; i < exps.Length; i++) exps[i] /= sum;
        return exps;
    }

    private static Rect ClampRect(Rect r, int w, int h)
    {
        int x = Math.Max(0, r.X);
        int y = Math.Max(0, r.Y);
        int rw = Math.Min(r.Width, w - x);
        int rh = Math.Min(r.Height, h - y);
        return new Rect(x, y, rw, rh);
    }

    public void Dispose()
    {
        _faceDetector.Dispose();
        _emotionModel.Dispose();
    }
}
