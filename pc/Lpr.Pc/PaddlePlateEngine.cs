using System.Diagnostics;
using System.Drawing;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Lpr.Pc;

/// <summary>
/// PaddleOCR 한국어 인식 모델 (PP-OCRv5 korean mobile rec, Apache-2.0) ONNX 실행기.
/// 입력 [1,3,48,W] BGR (x/255-0.5)/0.5, 출력 [1,T,C] 확률. C = blank + 사전 글자 + 공백.
/// </summary>
public sealed class OnnxPaddleRecognizer : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly string[] _chars;
    private int[] _allowed;

    public int MaxWidth { get; set; } = 320;

    public OnnxPaddleRecognizer(string modelPath, string dictPath)
    {
        _session = new InferenceSession(modelPath, new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL });
        _inputName = _session.InputMetadata.Keys.First();
        var dict = File.ReadAllLines(dictPath, Encoding.UTF8);
        _chars = new[] { "" }.Concat(dict).Append(" ").ToArray();
        _allowed = Enumerable.Range(0, _chars.Length).ToArray();
    }

    /// <summary>
    /// 디코딩 후보를 blank + 주어진 글자로 제한한다. 범용 OCR이라 번호판 '가'를 '기'나 '3'으로 읽는 일이 많아
    /// 숫자와 번호판 한글만 허용한다.
    /// </summary>
    public void RestrictTo(ISet<char> allowedChars)
    {
        _allowed = new[] { 0 }.Concat(Enumerable.Range(1, _chars.Length - 1)
            .Where(i => _chars[i].Length == 1 && allowedChars.Contains(_chars[i][0]))).ToArray();
    }

    /// <summary>BGR24 영역을 읽어 (원문, 평균 확률)</summary>
    public unsafe (string Text, float Confidence) Read(IntPtr bgr, int stride, Rectangle roi)
    {
        int h = 48, w = Math.Clamp((int)Math.Round(48.0 * roi.Width / Math.Max(1, roi.Height)), 16, MaxWidth);
        var input = new DenseTensor<float>(new[] { 1, 3, h, w });
        var buf = input.Buffer.Span;
        byte* src = (byte*)bgr;
        float sx = (float)roi.Width / w, sy = (float)roi.Height / h;
        int plane = h * w;
        for (int y = 0; y < h; y++)
        {
            float fy = (y + 0.5f) * sy - 0.5f;
            int y0 = Math.Clamp((int)MathF.Floor(fy), 0, roi.Height - 1), y1 = Math.Min(y0 + 1, roi.Height - 1);
            float wy = Math.Clamp(fy - y0, 0f, 1f);
            for (int x = 0; x < w; x++)
            {
                float fx = (x + 0.5f) * sx - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, roi.Width - 1), x1 = Math.Min(x0 + 1, roi.Width - 1);
                float wx = Math.Clamp(fx - x0, 0f, 1f);
                byte* r0 = src + (roi.Y + y0) * stride + roi.X * 3;
                byte* r1 = src + (roi.Y + y1) * stride + roi.X * 3;
                for (int c = 0; c < 3; c++)
                {
                    float v = (r0[x0 * 3 + c] * (1 - wx) + r0[x1 * 3 + c] * wx) * (1 - wy)
                            + (r1[x0 * 3 + c] * (1 - wx) + r1[x1 * 3 + c] * wx) * wy;
                    buf[c * plane + y * w + x] = (v / 255f - 0.5f) / 0.5f;
                }
            }
        }

        using var outs = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, input) });
        var p = outs.First().AsTensor<float>(); // [1,T,C]
        int t = p.Dimensions[1], nc = p.Dimensions[2];
        var sb = new StringBuilder();
        float sum = 0;
        int cnt = 0, prev = -1;
        for (int i = 0; i < t; i++)
        {
            int best = 0;
            float bp = float.MinValue;
            foreach (int k in _allowed)
            {
                if (k >= nc) continue;
                float v = p[0, i, k];
                if (v > bp) { bp = v; best = k; }
            }
            if (best != prev && best != 0 && best < _chars.Length)
            {
                sb.Append(_chars[best]);
                sum += bp;
                cnt++;
            }
            prev = best;
        }
        return (sb.ToString(), cnt > 0 ? sum / cnt : 0f);
    }

    public void Dispose() => _session.Dispose();
}

/// <summary>
/// 방식 D (PC 전용): 번호판 위치는 lpr-core(방식 B 경로, 선택 시 NN 검출기)로 찾고,
/// 글자는 PaddleOCR 한국어 모델로 읽는다. 번호판 형식(12가3456 / 123가4567)에 맞으면 인식 성공.
/// </summary>
public sealed class PaddlePlateEngine : IDisposable
{
    private static readonly Regex PlateRe = new(@"\d{2,3}[가-힣]\d{4}", RegexOptions.Compiled);
    private readonly LprEngine _locator;
    private readonly OnnxPaddleRecognizer _paddle;
    private readonly HashSet<char> _allowed = new();

    public PaddlePlateEngine(string lprnetPath, string paddleModelPath, string paddleDictPath,
        int maxWidth = 640, int maxHeight = 480, string? detectorPath = null)
    {
        _locator = new LprEngine(lprnetPath, RecognitionMethod.Sequence, maxWidth, maxHeight, detectorPath);
        _paddle = new OnnxPaddleRecognizer(paddleModelPath, paddleDictPath);
        int n = NativeMethods.lpr_num_classes();
        for (int i = 0; i < n; i++)
        {
            var s = System.Runtime.InteropServices.Marshal.PtrToStringUTF8(NativeMethods.lpr_class_label(i));
            if (!string.IsNullOrEmpty(s)) _allowed.Add(s[0]);
        }
        _paddle.RestrictTo(_allowed);
    }

    public int MaxWidth => _locator.MaxWidth;
    public int MaxHeight => _locator.MaxHeight;
    public bool UsesNnDetector => _locator.UsesNnDetector;
    public string DetectorInput => _locator.DetectorInput;

    public LprResult RecognizeBgr(IntPtr data, int width, int height, int stride)
    {
        long t0 = Stopwatch.GetTimestamp();
        var loc = _locator.RecognizeBgr(data, width, height, stride);
        var plate = loc.Plate;
        if (plate.Width <= 0 || plate.Height <= 0) plate = new Rectangle(0, 0, width, height);
        // lpr-core 번호판 영역에는 좌우 w/8, 상하 h/5 여백이 들어 있어 조금 줄여 글자 줄만 남긴다
        // (실사진 55장: 그대로 26장 → 줄이면 40장 정답, training/paddle_rec.py 와 동일)
        int px = plate.Width * 10 / 100, py = plate.Height * 20 / 100;
        var roi = Rectangle.Intersect(new Rectangle(plate.X + px, plate.Y + py, plate.Width - 2 * px, plate.Height - 2 * py),
            new Rectangle(0, 0, width, height));
        if (roi.Width < 8 || roi.Height < 8) roi = new Rectangle(0, 0, width, height);

        long t1 = Stopwatch.GetTimestamp();
        var (raw, conf) = _paddle.Read(data, stride, roi);
        double ocrMs = Stopwatch.GetElapsedTime(t1).TotalMilliseconds;
        string clean = new(raw.Where(_allowed.Contains).ToArray());
        var m = PlateRe.Match(clean);
        return loc with
        {
            Found = m.Success,
            Text = m.Success ? m.Value : raw,
            Confidence = conf,
            Plate = plate,
            Chars = Array.Empty<Rectangle>(),
            SegmentMs = 0,
            ClassifyMs = ocrMs,
            DetectMs = loc.PreprocessMs + loc.DetectMs + loc.SegmentMs + loc.ClassifyMs, // 위치 찾기 전체
            PreprocessMs = 0,
            TotalMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds,
        };
    }

    public void Dispose()
    {
        _locator.Dispose();
        _paddle.Dispose();
    }
}
