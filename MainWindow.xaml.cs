using System.Diagnostics;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using OpenCvSharp;
using OpenCvSharp.WpfExtensions;
using Window = System.Windows.Window;
using Point = OpenCvSharp.Point;
using Size = OpenCvSharp.Size;
using Rect = OpenCvSharp.Rect;

namespace EmotionMirror;

public partial class MainWindow : Window
{
    // (label, brush) for each FER+ class
    private static readonly (string Name, Color Color)[] EmotionPalette =
    {
        ("neutral",   Color.FromRgb(0x9A, 0xA6, 0xBF)),
        ("happiness", Color.FromRgb(0xFA, 0xCC, 0x15)),
        ("surprise",  Color.FromRgb(0xFB, 0x92, 0x3C)),
        ("sadness",   Color.FromRgb(0x60, 0xA5, 0xFA)),
        ("anger",     Color.FromRgb(0xF8, 0x71, 0x71)),
        ("disgust",   Color.FromRgb(0x34, 0xD3, 0x99)),
        ("fear",      Color.FromRgb(0xA7, 0x8B, 0xFA)),
        ("contempt",  Color.FromRgb(0xF0, 0x71, 0xB6)),
    };

    private readonly Border[] _bars = new Border[8];
    private readonly TextBlock[] _barNums = new TextBlock[8];
    private readonly TextBlock[] _barNames = new TextBlock[8];

    private VideoCapture? _cap;
    private EmotionPipeline? _pipeline;
    private CancellationTokenSource? _cts;
    private Task? _loop;

    public MainWindow()
    {
        InitializeComponent();
        BuildBars();
        Loaded += async (_, _) => await StartAsync();
        Closing += (_, _) => Stop();
    }

    private void BuildBars()
    {
        for (int i = 0; i < EmotionPalette.Length; i++)
        {
            var (name, color) = EmotionPalette[i];

            var row = new Grid { Margin = new Thickness(0, 0, 0, 9) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(86) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(38) });

            var nameTb = new TextBlock
            {
                Text = name,
                Foreground = new SolidColorBrush(Color.FromRgb(0x9A, 0xA6, 0xBF)),
                FontSize = 12,
                VerticalAlignment = VerticalAlignment.Center,
            };
            Grid.SetColumn(nameTb, 0);
            row.Children.Add(nameTb);
            _barNames[i] = nameTb;

            var track = new Border
            {
                Background = new SolidColorBrush(Color.FromArgb(0x40, 0xFF, 0xFF, 0xFF)),
                CornerRadius = new CornerRadius(999),
                Height = 7,
                Margin = new Thickness(8, 0, 8, 0),
                VerticalAlignment = VerticalAlignment.Center,
                ClipToBounds = true,
            };
            var fill = new Border
            {
                CornerRadius = new CornerRadius(999),
                Background = new SolidColorBrush(color),
                HorizontalAlignment = HorizontalAlignment.Left,
                Width = 0,
            };
            track.Child = fill;
            Grid.SetColumn(track, 1);
            row.Children.Add(track);
            _bars[i] = fill;

            var num = new TextBlock
            {
                Text = "0",
                Foreground = new SolidColorBrush(Color.FromRgb(0xE7, 0xEC, 0xF5)),
                FontSize = 12,
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                VerticalAlignment = VerticalAlignment.Center,
                HorizontalAlignment = HorizontalAlignment.Right,
            };
            Grid.SetColumn(num, 2);
            row.Children.Add(num);
            _barNums[i] = num;

            BarsPanel.Children.Add(row);

            // Bind track width changes to fill width updates after layout
            track.SizeChanged += (_, _) =>
            {
                if (fill.Tag is double pct)
                    fill.Width = Math.Max(0, (track.ActualWidth - 0) * pct);
            };
        }
    }

    private async Task StartAsync()
    {
        try
        {
            var (cascadePath, modelPath) = await ModelManager.EnsureAsync(
                msg => Dispatcher.Invoke(() => StatusText.Text = msg));

            Dispatcher.Invoke(() => StatusText.Text = "starting camera…");
            _pipeline = new EmotionPipeline(cascadePath, modelPath);
            _cap = new VideoCapture(0, VideoCaptureAPIs.DSHOW);
            if (!_cap.IsOpened())
                throw new InvalidOperationException("Could not open webcam (index 0).");

            _cap.Set(VideoCaptureProperties.FrameWidth, 1280);
            _cap.Set(VideoCaptureProperties.FrameHeight, 720);

            Dispatcher.Invoke(() =>
            {
                StatusText.Text = "running";
                StatusDot.Fill = new SolidColorBrush(Color.FromRgb(0x34, 0xD3, 0x99));
            });

            _cts = new CancellationTokenSource();
            _loop = Task.Run(() => Loop(_cts.Token));
        }
        catch (Exception ex)
        {
            Dispatcher.Invoke(() => StatusText.Text = "error: " + ex.Message);
        }
    }

    private void Loop(CancellationToken ct)
    {
        var frame = new Mat();
        var sw = Stopwatch.StartNew();
        long lastTick = sw.ElapsedMilliseconds;
        double fps = 0;
        bool resReported = false;

        while (!ct.IsCancellationRequested)
        {
            if (!_cap!.Read(frame) || frame.Empty()) continue;
            Cv2.Flip(frame, frame, FlipMode.Y);

            EmotionResult? result = null;
            try { result = _pipeline?.Process(frame); }
            catch { /* swallow per-frame errors */ }

            if (result is { Face: var rect })
            {
                Cv2.Rectangle(frame, rect, new Scalar(110, 231, 110), 2, LineTypes.AntiAlias);
                int dom = ArgMax(result.Probabilities);
                var (label, _) = EmotionPalette[dom];
                Cv2.PutText(frame, label, new Point(rect.X, rect.Y - 10),
                    HersheyFonts.HersheySimplex, 0.7, new Scalar(110, 231, 110), 2, LineTypes.AntiAlias);
            }

            var bmp = frame.ToBitmapSource();
            bmp.Freeze();

            long now = sw.ElapsedMilliseconds;
            long dt = Math.Max(1, now - lastTick);
            lastTick = now;
            fps = 0.9 * fps + 0.1 * (1000.0 / dt);

            int w = frame.Width, h = frame.Height;
            double fpsCopy = fps;

            Dispatcher.BeginInvoke(new Action(() =>
            {
                VideoImage.Source = bmp;
                FpsText.Text = $"{fpsCopy:F0} fps";
                if (!resReported)
                {
                    ResText.Text = $"{w}×{h}";
                }
                UpdateSidebar(result);
            }));
            resReported = true;
        }
    }

    private void UpdateSidebar(EmotionResult? result)
    {
        if (result == null)
        {
            DominantText.Text = "no face";
            DominantText.Foreground = new SolidColorBrush(Color.FromRgb(0x9A, 0xA6, 0xBF));
            DominantSub.Text = "step into frame";
            DominantCard.BorderBrush = new SolidColorBrush(Color.FromRgb(0x1F, 0x2A, 0x44));
            for (int i = 0; i < 8; i++) SetBar(i, 0f);
            return;
        }

        var probs = result.Probabilities;
        int dom = ArgMax(probs);
        var (label, color) = EmotionPalette[dom];

        DominantText.Text = label;
        DominantText.Foreground = new SolidColorBrush(color);
        DominantSub.Text = $"confidence {probs[dom]:P0}";
        DominantCard.BorderBrush = new SolidColorBrush(Color.FromArgb(0x88, color.R, color.G, color.B));

        for (int i = 0; i < 8; i++) SetBar(i, probs[i]);
    }

    private void SetBar(int i, float pct)
    {
        var fill = _bars[i];
        fill.Tag = (double)pct;
        // Track width = parent ActualWidth (track is the parent)
        if (fill.Parent is Border track)
        {
            double trackW = track.ActualWidth;
            if (trackW > 0) fill.Width = trackW * pct;
        }
        _barNums[i].Text = ((int)Math.Round(pct * 100)).ToString();
    }

    private static int ArgMax(float[] a)
    {
        int idx = 0;
        float best = a[0];
        for (int i = 1; i < a.Length; i++)
            if (a[i] > best) { best = a[i]; idx = i; }
        return idx;
    }

    private void Stop()
    {
        try { _cts?.Cancel(); _loop?.Wait(500); } catch { }
        _cap?.Dispose();
        _pipeline?.Dispose();
    }
}
