using Lpr.Pc;
using OpenCvSharp;

namespace LprApp;

/// <summary>영상 입력 (PC 웹캠, JPEG 폴더 / 3단계에서 ESP32 스트림 추가)</summary>
public interface IFrameSource : IDisposable
{
    string Name { get; }
    /// <summary>프레임을 읽는다. 더 없으면 false. fileName은 폴더 입력일 때만.</summary>
    bool TryRead(out Mat frame, out string? fileName);
    bool IsFinite { get; }
    int Count { get; }
}

public sealed class CameraSource : IFrameSource
{
    private readonly VideoCapture _cap;

    public CameraSource(int index, int width = 640, int height = 480)
    {
        _cap = new VideoCapture(index, VideoCaptureAPIs.DSHOW);
        if (!_cap.IsOpened())
        {
            _cap.Dispose();
            _cap = new VideoCapture(index);
        }
        if (!_cap.IsOpened()) throw new InvalidOperationException($"카메라 {index}번을 열 수 없습니다");
        _cap.Set(VideoCaptureProperties.FrameWidth, width);
        _cap.Set(VideoCaptureProperties.FrameHeight, height);
        Name = $"PC 카메라 {index}";
    }

    public string Name { get; }
    public bool IsFinite => false;
    public int Count => 0;

    public bool TryRead(out Mat frame, out string? fileName)
    {
        fileName = null;
        frame = new Mat();
        if (!_cap.Read(frame) || frame.Empty())
        {
            frame.Dispose();
            return false;
        }
        return true;
    }

    public void Dispose() => _cap.Dispose();
}

public sealed class FolderSource : IFrameSource
{
    private readonly string[] _files;
    private int _pos;

    public FolderSource(string folder)
    {
        _files = Directory.EnumerateFiles(folder)
            .Where(f => f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
                        f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase))
            .OrderBy(f => f, StringComparer.OrdinalIgnoreCase)
            .ToArray();
        Name = $"JPEG 폴더 ({_files.Length}장)";
    }

    public string Name { get; }
    public bool IsFinite => true;
    public int Count => _files.Length;

    public bool TryRead(out Mat frame, out string? fileName)
    {
        while (_pos < _files.Length)
        {
            fileName = _files[_pos++];
            // 한글 경로 대응: 바이트로 읽어서 디코딩
            frame = Cv2.ImDecode(File.ReadAllBytes(fileName), ImreadModes.Color);
            if (!frame.Empty()) return true;
            frame.Dispose();
        }
        frame = new Mat();
        fileName = null;
        return false;
    }

    public void Dispose() { }
}

/// <summary>인식 모듈 (PC CPU / 3단계에서 ESP32-CAM, ESP32-S3 추가)</summary>
public interface IRecognizer : IDisposable
{
    string Name { get; }
    int MaxWidth { get; }
    int MaxHeight { get; }
    LprResult Recognize(Mat bgr);
}

public sealed class PcRecognizer : IRecognizer
{
    private readonly LprEngine? _engine;
    private readonly PaddlePlateEngine? _paddle;
    private readonly RecognitionMethod _method;
    private readonly bool _nn;
    private readonly string _detInput;

    public const string PaddleModel = "paddle_korean_rec.onnx";
    public const string PaddleDict = "paddle_korean_dict.txt";

    /// <summary>NN 검출기 모델 파일 (models/ 폴더, 동적 입력 모델 우선)</summary>
    public static string? FindDetector()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "models");
        foreach (var n in new[] { "plate_kr_rtmdet_v4_dyn.onnx", "plate_kr_rtmdet_v4.onnx" })
            if (File.Exists(Path.Combine(dir, n))) return Path.Combine(dir, n);
        return null;
    }

    public PcRecognizer(RecognitionMethod method, bool nnDetector = false)
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "models");
        string? det = null;
        if (nnDetector)
            det = FindDetector() ?? throw new FileNotFoundException(
                "NN 검출기 모델이 없습니다. models/plate_kr_rtmdet_v4.onnx 를 받아 두세요 (README의 'NN 번호판 검출기' 참고).");
        _method = method;
        if (method == RecognitionMethod.PaddleOcr)
        {
            string rec = Path.Combine(dir, PaddleModel), dict = Path.Combine(dir, PaddleDict);
            if (!File.Exists(rec) || !File.Exists(dict))
                throw new FileNotFoundException(
                    $"방식 D 모델이 없습니다. models/{PaddleModel}, models/{PaddleDict} 를 받아 두세요 (README의 '방식 D' 참고).");
            _paddle = new PaddlePlateEngine(Path.Combine(dir, "lprnet.onnx"), rec, dict, detectorPath: det);
            _nn = _paddle.UsesNnDetector;
            _detInput = _paddle.DetectorInput;
            return;
        }
        string model = method switch
        {
            RecognitionMethod.Sequence => "lprnet.onnx",
            RecognitionMethod.HogSvm => "char_hog_svm.bin",
            _ => "char_cnn.onnx",
        };
        _engine = new LprEngine(Path.Combine(dir, model), method, detectorPath: det);
        _nn = _engine.UsesNnDetector;
        _detInput = _engine.DetectorInput;
    }

    public string Name => $"{LprEngine.ModuleName} (lpr-core {LprEngine.CoreVersion}, " +
                          (_method switch
                          {
                              RecognitionMethod.Sequence => "방식 B: LPRNet",
                              RecognitionMethod.HogSvm => "방식 C: HOG+SVM",
                              RecognitionMethod.PaddleOcr => "방식 D: PaddleOCR 한국어",
                              _ => "방식 A: 분할+CNN",
                          }) +
                          (_nn ? $", NN 검출 {_detInput})" : ", 고전 CV 검출)");
    public int MaxWidth => _engine?.MaxWidth ?? _paddle!.MaxWidth;
    public int MaxHeight => _engine?.MaxHeight ?? _paddle!.MaxHeight;

    public LprResult Recognize(Mat bgr)
    {
        using var cont = bgr.IsContinuous() ? null : bgr.Clone();
        var m = cont ?? bgr;
        return _engine != null
            ? _engine.RecognizeBgr(m.Data, m.Width, m.Height, (int)m.Step())
            : _paddle!.RecognizeBgr(m.Data, m.Width, m.Height, (int)m.Step());
    }

    public void Dispose()
    {
        _engine?.Dispose();
        _paddle?.Dispose();
    }
}

public static class ImageUtil
{
    /// <summary>최대 크기보다 크면 비율 유지 축소 (항상 새 Mat 반환)</summary>
    public static Mat FitTo(Mat src, int maxW, int maxH)
    {
        if (src.Width <= maxW && src.Height <= maxH) return src.Clone();
        double s = Math.Min((double)maxW / src.Width, (double)maxH / src.Height);
        var dst = new Mat();
        Cv2.Resize(src, dst, new OpenCvSharp.Size((int)(src.Width * s), (int)(src.Height * s)), 0, 0, InterpolationFlags.Area);
        return dst;
    }
}
