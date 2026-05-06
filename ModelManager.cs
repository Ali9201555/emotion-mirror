using System.IO;
using System.Net.Http;

namespace EmotionMirror;

public static class ModelManager
{
    private const string ModelUrl =
        "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx";
    private const string CascadeUrl =
        "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml";

    public static async Task<(string cascade, string model)> EnsureAsync(Action<string> progress)
    {
        var dir = Path.Combine(AppContext.BaseDirectory, "Models");
        Directory.CreateDirectory(dir);

        var modelPath = Path.Combine(dir, "emotion-ferplus-8.onnx");
        var cascadePath = Path.Combine(dir, "haarcascade_frontalface_default.xml");

        using var http = new HttpClient { Timeout = TimeSpan.FromMinutes(5) };

        if (!File.Exists(cascadePath))
        {
            progress("downloading face detector…");
            var bytes = await http.GetByteArrayAsync(CascadeUrl);
            await File.WriteAllBytesAsync(cascadePath, bytes);
        }

        if (!File.Exists(modelPath))
        {
            progress("downloading FER+ emotion model (~35 MB)…");
            var bytes = await http.GetByteArrayAsync(ModelUrl);
            await File.WriteAllBytesAsync(modelPath, bytes);
        }

        progress("ready");
        return (cascadePath, modelPath);
    }
}
