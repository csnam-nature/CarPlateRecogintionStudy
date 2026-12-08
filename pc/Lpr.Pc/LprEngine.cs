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
    double TotalMs);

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
    private IntPtr _ctx;

    /// <param name="modelPath">방식 A: char_cnn.onnx, 방식 B: lprnet.onnx</param>
    public LprEngine(string modelPath, RecognitionMethod method = RecognitionMethod.Segment,
        int maxWidth = 640, int maxHeight = 480)
    {
        Method = method;
        if (method == RecognitionMethod.Segment) _classifier = new OnnxCharClassifier(modelPath);
        else _seq = new OnnxSeqRecognizer(modelPath);

        _classifyFn = (user, chars, n, probs, nc) =>
        {
            try
            {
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
        cfg.Method = (int)method;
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
        if (_seq != null && _seq.NumClassesWithBlank != nc + 1)
            throw new InvalidOperationException($"LPRNet 출력 크기({_seq.NumClassesWithBlank})가 클래스 수+1({nc + 1})과 다릅니다");
    }

    public RecognitionMethod Method { get; }

    public int MaxWidth { get; }
    public int MaxHeight { get; }

    public static string CoreVersion => Marshal.PtrToStringAnsi(NativeMethods.lpr_version()) ?? "?";

    /// <summary>BGR24 이미지(OpenCV Mat 데이터) 인식. 크기는 MaxWidth x MaxHeight 이하.</summary>
    public LprResult RecognizeBgr(IntPtr data, int width, int height, int stride)
    {
        if (_ctx == IntPtr.Zero) throw new ObjectDisposedException(nameof(LprEngine));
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
        GC.KeepAlive(_classifyFn);
        GC.KeepAlive(_seqFn);
        GC.KeepAlive(_nowFn);
    }
}
