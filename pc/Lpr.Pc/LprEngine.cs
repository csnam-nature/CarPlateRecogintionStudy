using System.Diagnostics;
using System.Drawing;
using System.Runtime.InteropServices;
using System.Text;

namespace Lpr.Pc;

/// <summary>인식 방식</summary>
public enum RecognitionMethod
{
    /// <summary>방식 A: 글자 분할 + 글자 분류 CNN (models/char_cnn.onnx)</summary>
    Segment = 0,
    /// <summary>방식 B: LPRNet, 번호판 통째로 인식 (models/lprnet.onnx)</summary>
    Sequence = 1,
    /// <summary>방식 C: 글자 분할 + HOG 특징 + 선형 SVM, 딥러닝 없음 (models/char_hog_svm.bin)</summary>
    HogSvm = 2,
    /// <summary>방식 D (PC 전용): 위치는 lpr-core, 글자는 PaddleOCR 한국어 모델. <see cref="PaddlePlateEngine"/> 사용</summary>
    PaddleOcr = 3,
}

/// <summary>인식 결과</summary>
public sealed record LprResult(
    bool Found,
    string Text,
    float Confidence,
    bool IsEv,
    Rectangle Plate,
    Rectangle[] Chars,
    int NumCandidates,
    double PreprocessMs,
    double DetectMs,
    double SegmentMs,
    double ClassifyMs,
    double TotalMs)
{
    /// <summary>JPEG 디코딩 시간 (ESP32 모듈, 장치 안에서 측정)</summary>
    public double DecodeMs { get; init; }

    /// <summary>PC에서 잰 요청~응답 전체 시간 (ESP32 모듈: 전송 + 디코딩 + 인식)</summary>
    public double RoundTripMs { get; init; }
}

/// <summary>
/// PC CPU 번호판 인식 모듈. lpr-core(C, ESP32와 같은 코드) + ONNX Runtime 글자 분류기.
/// 한 인스턴스는 한 스레드에서만 사용한다.
/// </summary>
public sealed unsafe class LprEngine : IDisposable
{
    public const string ModuleName = "PC CPU";

    private readonly OnnxCharClassifier? _classifier;
    private readonly OnnxSeqRecognizer? _seq;
    private readonly NativeMethods.ClassifyFn _classifyFn; // GC 방지용 참조 유지
    private readonly NativeMethods.SeqFn _seqFn;
    private readonly NativeMethods.NowUsFn _nowFn;
    private readonly OnnxPlateDetector? _detector;
    private IntPtr _hog;
    private byte[] _cropBuf = Array.Empty<byte>();
    private IntPtr _ctx;

    /// <param name="modelPath">방식 A: char_cnn.onnx, 방식 B: lprnet.onnx</param>
    /// <param name="detectorPath">
    /// null 이면 lpr-core의 고전 CV 검출(ESP32와 동일). 지정하면 kr-plate-detector(NN)로 번호판을 찾고
    /// 잘라낸 번호판만 lpr-core에 넘긴다 (PC 전용).
    /// </param>
    public LprEngine(string modelPath, RecognitionMethod method = RecognitionMethod.Segment,
        int maxWidth = 640, int maxHeight = 480, string? detectorPath = null)
    {
        // 네이티브 dll이 이 C# 코드와 다른 버전이면 구조체 배치가 어긋나 결과가 엉망이 된다
        string core = CoreVersion;
        if (core != ExpectedCoreVersion)
            throw new InvalidOperationException(
                $"lprcore 네이티브 라이브러리 버전({core})이 필요한 버전({ExpectedCoreVersion})과 다릅니다. " +
                ".\\build_native.bat 을 다시 실행해 lprcore.dll 을 새로 빌드한 뒤 솔루션을 다시 빌드하세요.");
        if (method == RecognitionMethod.PaddleOcr)
            throw new ArgumentException("방식 D는 PaddlePlateEngine 으로 만드세요", nameof(method));
        Method = method;
        if (detectorPath != null) _detector = new OnnxPlateDetector(detectorPath, maxWidth, maxHeight);
        if (method == RecognitionMethod.Segment) _classifier = new OnnxCharClassifier(modelPath);
        else if (method == RecognitionMethod.Sequence) _seq = new OnnxSeqRecognizer(modelPath);
        else
        {
            var bytes = File.ReadAllBytes(modelPath); // 한글 경로 대응: C#에서 읽어 메모리로 전달
            _hog = NativeMethods.lpr_hog_load_mem(bytes, (UIntPtr)bytes.Length);
            if (_hog == IntPtr.Zero) throw new InvalidOperationException($"HOG+SVM 모델 형식 오류: {modelPath}");
        }

        _classifyFn = (user, chars, n, probs, nc) =>
        {
            try
            {
                if (_hog != IntPtr.Zero) return NativeMethods.lpr_hog_classify(_hog, chars, n, probs, nc);
                _classifier!.Classify(chars, n, probs, nc);
                return 0;
            }
            catch
            {
                return -1;
            }
        };
        _seqFn = (user, plate, probs, maxT, nc1) =>
        {
            try { return _seq!.Recognize(plate, probs, maxT, nc1); }
            catch { return -1; }
        };
        _nowFn = () => (long)(Stopwatch.GetTimestamp() * (1_000_000.0 / Stopwatch.Frequency));

        NativeMethods.lpr_default_config(out var cfg);
        cfg.MaxWidth = maxWidth;
        cfg.MaxHeight = maxHeight;
        cfg.Method = method == RecognitionMethod.Sequence ? 1 : 0; // 방식 C는 core에서 방식 A 경로(분할) 사용
        cfg.Classify = Marshal.GetFunctionPointerForDelegate(_classifyFn);
        cfg.Seq = Marshal.GetFunctionPointerForDelegate(_seqFn);
        cfg.NowUs = Marshal.GetFunctionPointerForDelegate(_nowFn);
        _ctx = NativeMethods.lpr_create(ref cfg);
        if (_ctx == IntPtr.Zero) throw new InvalidOperationException("lpr_create 실패");

        MaxWidth = maxWidth;
        MaxHeight = maxHeight;
        int nc = NativeMethods.lpr_num_classes();
        if (_classifier != null && _classifier.NumClasses != nc)
            throw new InvalidOperationException($"모델 클래스 수({_classifier.NumClasses})와 lpr-core 클래스 수({nc})가 다릅니다");
        if (_hog != IntPtr.Zero && NativeMethods.lpr_hog_num_classes(_hog) != nc)
            throw new InvalidOperationException($"HOG 모델 클래스 수({NativeMethods.lpr_hog_num_classes(_hog)})와 lpr-core 클래스 수({nc})가 다릅니다");
        if (_seq != null && _seq.NumClassesWithBlank != nc + 1)
            throw new InvalidOperationException($"LPRNet 출력 크기({_seq.NumClassesWithBlank})가 클래스 수+1({nc + 1})과 다릅니다");
    }

    /// <summary>이 C# 모듈이 맞춰진 lpr-core 버전 (core/include/lpr_core.h 의 LPR_VERSION)</summary>
    public const string ExpectedCoreVersion = "0.3.0";

    public RecognitionMethod Method { get; }

    /// <summary>NN 검출기 사용 여부</summary>
    public bool UsesNnDetector => _detector != null;

    /// <summary>NN 검출기 입력 크기 (사용 시)</summary>
    public string DetectorInput => _detector == null ? "-" : $"{_detector.InputWidth}x{_detector.InputHeight}";

    public int MaxWidth { get; }
    public int MaxHeight { get; }

    public static string CoreVersion => Marshal.PtrToStringAnsi(NativeMethods.lpr_version()) ?? "?";

    /// <summary>BGR24 이미지(OpenCV Mat 데이터) 인식. 크기는 MaxWidth x MaxHeight 이하.</summary>
    public LprResult RecognizeBgr(IntPtr data, int width, int height, int stride)
    {
        if (_ctx == IntPtr.Zero) throw new ObjectDisposedException(nameof(LprEngine));
        if (_detector != null) return RecognizeWithDetector(data, width, height, stride);
        return RecognizeCore(data, width, height, stride);
    }

    private LprResult RecognizeCore(IntPtr data, int width, int height, int stride)
    {
        var img = new NativeMethods.LprImage
        {
            Data = data,
            Width = width,
            Height = height,
            Stride = stride,
            Format = (int)NativeMethods.Format.Bgr24,
        };
        int rc = NativeMethods.lpr_recognize(_ctx, ref img, out var r);
        if (rc != 0) throw new InvalidOperationException($"lpr_recognize 오류 {rc}");
        return Convert(r);
    }

    /// <summary>NN 검출 → 여백 포함 크롭(높이 96 기준 리사이즈) → lpr-core → 좌표 복원</summary>
    private unsafe LprResult RecognizeWithDetector(IntPtr data, int width, int height, int stride)
    {
        long t0 = Stopwatch.GetTimestamp();
        var boxes = _detector!.Detect(data, width, height, stride);
        double detMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        if (boxes.Count == 0)
        {
            var r0 = RecognizeCore(data, width, height, stride); // 못 찾으면 고전 CV 검출로 대체
            return r0 with { DetectMs = r0.DetectMs + detMs, TotalMs = r0.TotalMs + detMs };
        }

        var b = boxes[0];
        float px = b.Width * 0.08f, py = b.Height * 0.25f;
        int x1 = Math.Clamp((int)(b.X1 - px), 0, width - 1), y1 = Math.Clamp((int)(b.Y1 - py), 0, height - 1);
        int x2 = Math.Clamp((int)(b.X2 + px), x1 + 1, width), y2 = Math.Clamp((int)(b.Y2 + py), y1 + 1, height);
        int cw = x2 - x1, ch = y2 - y1;
        float s = Math.Min(Math.Min((float)MaxWidth / cw, (float)MaxHeight / ch), Math.Max(1f, 96f / ch));
        int dw = Math.Clamp((int)(cw * s), 32, MaxWidth), dh = Math.Clamp((int)(ch * s), 32, MaxHeight);
        int dstride = dw * 3;
        if (_cropBuf.Length < dstride * dh) _cropBuf = new byte[dstride * dh];

        fixed (byte* dst = _cropBuf)
        {
            byte* src = (byte*)data;
            float sx = (float)cw / dw, sy = (float)ch / dh;
            for (int y = 0; y < dh; y++)
            {
                float fy = (y + 0.5f) * sy - 0.5f;
                int yy0 = Math.Clamp((int)MathF.Floor(fy), 0, ch - 1), yy1 = Math.Min(yy0 + 1, ch - 1);
                float wy = Math.Clamp(fy - yy0, 0f, 1f);
                byte* r0p = src + (y1 + yy0) * stride + x1 * 3, r1p = src + (y1 + yy1) * stride + x1 * 3;
                for (int x = 0; x < dw; x++)
                {
                    float fx = (x + 0.5f) * sx - 0.5f;
                    int xx0 = Math.Clamp((int)MathF.Floor(fx), 0, cw - 1), xx1 = Math.Min(xx0 + 1, cw - 1);
                    float wx = Math.Clamp(fx - xx0, 0f, 1f);
                    for (int c = 0; c < 3; c++)
                    {
                        float v = (r0p[xx0 * 3 + c] * (1 - wx) + r0p[xx1 * 3 + c] * wx) * (1 - wy)
                                + (r1p[xx0 * 3 + c] * (1 - wx) + r1p[xx1 * 3 + c] * wx) * wy;
                        dst[y * dstride + x * 3 + c] = (byte)Math.Clamp(v + 0.5f, 0f, 255f);
                    }
                }
            }
            var r = RecognizeCore((IntPtr)dst, dw, dh, dstride);

            // 크롭 좌표 → 원본 좌표
            float kx = (float)cw / dw, ky = (float)ch / dh;
            Rectangle Map(Rectangle q) => new(x1 + (int)(q.X * kx), y1 + (int)(q.Y * ky),
                Math.Max(1, (int)(q.Width * kx)), Math.Max(1, (int)(q.Height * ky)));
            var plate = r.Found ? Map(r.Plate)
                : new Rectangle((int)b.X1, (int)b.Y1, (int)b.Width, (int)b.Height);
            return r with
            {
                Plate = plate,
                Chars = r.Chars.Select(Map).ToArray(),
                NumCandidates = boxes.Count,
                DetectMs = r.DetectMs + detMs,
                TotalMs = Stopwatch.GetElapsedTime(t0).TotalMilliseconds, // 검출+크롭+core 전체
            };
        }
    }

    private static LprResult Convert(NativeMethods.LprResult r)
    {
        int len = 0;
        while (len < NativeMethods.MaxText && r.Text[len] != 0) len++;
        string text = Encoding.UTF8.GetString(r.Text, len);
        var chars = new Rectangle[r.NumChars];
        for (int i = 0; i < r.NumChars; i++)
        {
            // 글자 좌표는 번호판 기준 → 이미지 좌표로 변환
            chars[i] = new Rectangle(r.Plate.X + r.Chars[i * 4], r.Plate.Y + r.Chars[i * 4 + 1],
                r.Chars[i * 4 + 2], r.Chars[i * 4 + 3]);
        }
        return new LprResult(
            r.Found != 0, text, r.Confidence, r.IsEv != 0,
            new Rectangle(r.Plate.X, r.Plate.Y, r.Plate.W, r.Plate.H), chars, r.NumCandidates,
            r.TPreprocessUs / 1000.0, r.TDetectUs / 1000.0, r.TSegmentUs / 1000.0,
            r.TClassifyUs / 1000.0, r.TTotalUs / 1000.0);
    }

    public void Dispose()
    {
        if (_ctx != IntPtr.Zero)
        {
            NativeMethods.lpr_destroy(_ctx);
            _ctx = IntPtr.Zero;
        }
        _classifier?.Dispose();
        _seq?.Dispose();
        _detector?.Dispose();
        if (_hog != IntPtr.Zero)
        {
            NativeMethods.lpr_hog_free(_hog);
            _hog = IntPtr.Zero;
        }
        GC.KeepAlive(_classifyFn);
        GC.KeepAlive(_seqFn);
        GC.KeepAlive(_nowFn);
    }
}
