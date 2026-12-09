using System.Diagnostics;
using System.Drawing;
using System.Net.Http.Headers;
using System.Text.Json;
using Lpr.Pc;
using OpenCvSharp;

namespace LprApp;

/// <summary>ESP32 펌웨어(esp32/firmware) HTTP 클라이언트</summary>
public sealed class Esp32Client : IDisposable
{
    private readonly HttpClient _http;

    public Esp32Client(string host)
    {
        host = host.Trim();
        if (!host.StartsWith("http", StringComparison.OrdinalIgnoreCase)) host = "http://" + host;
        _http = new HttpClient { BaseAddress = new Uri(host.TrimEnd('/') + "/"), Timeout = TimeSpan.FromSeconds(20) };
    }

    public string Module { get; private set; } = "ESP32";
    public string Core { get; private set; } = "?";
    public bool HasCamera { get; private set; }

    /// <summary>/info 로 연결 확인</summary>
    public void Connect()
    {
        var json = _http.GetStringAsync("info").GetAwaiter().GetResult();
        using var doc = JsonDocument.Parse(json);
        var r = doc.RootElement;
        Module = r.GetProperty("module").GetString() ?? "ESP32";
        Core = r.GetProperty("core").GetString() ?? "?";
        HasCamera = r.GetProperty("camera").GetBoolean();
    }

    public static char MethodChar(RecognitionMethod m) => m switch
    {
        RecognitionMethod.Segment => 'A',
        RecognitionMethod.Sequence => 'B',
        RecognitionMethod.HogSvm => 'C',
        _ => throw new NotSupportedException("방식 D(PaddleOCR)는 PC 전용입니다. ESP32에서는 A/B/C를 고르세요."),
    };

    public LprResult RecognizeJpeg(byte[] jpeg, char method)
    {
        var sw = Stopwatch.StartNew();
        using var content = new ByteArrayContent(jpeg);
        content.Headers.ContentType = new MediaTypeHeaderValue("image/jpeg");
        using var resp = _http.PostAsync($"recognize?method={method}", content).GetAwaiter().GetResult();
        resp.EnsureSuccessStatusCode();
        string json = resp.Content.ReadAsStringAsync().GetAwaiter().GetResult();
        return Parse(json, sw.Elapsed.TotalMilliseconds);
    }

    /// <summary>ESP32 카메라로 찍어 인식. 사진(JPEG)도 함께 받아 온다</summary>
    public (LprResult Result, byte[] Jpeg) RecognizeCamera(char method)
    {
        var sw = Stopwatch.StartNew();
        string json = _http.GetStringAsync($"recognize_cam?method={method}").GetAwaiter().GetResult();
        double rt = sw.Elapsed.TotalMilliseconds;
        byte[] jpg = _http.GetByteArrayAsync("last.jpg").GetAwaiter().GetResult();
        return (Parse(json, rt), jpg);
    }

    private static LprResult Parse(string json, double roundTripMs)
    {
        using var doc = JsonDocument.Parse(json);
        var r = doc.RootElement;
        if (!r.GetProperty("ok").GetBoolean())
            throw new InvalidOperationException($"ESP32 인식 오류 {r.GetProperty("error").GetInt32()} (JPEG가 640x480보다 크거나 손상됨)");
        var p = r.GetProperty("plate");
        double D(string k) => r.GetProperty(k).GetDouble();
        return new LprResult(
            r.GetProperty("found").GetBoolean(),
            r.GetProperty("text").GetString() ?? "",
            (float)D("confidence"),
            r.GetProperty("is_ev").GetBoolean(),
            new Rectangle(p[0].GetInt32(), p[1].GetInt32(), p[2].GetInt32(), p[3].GetInt32()),
            Array.Empty<Rectangle>(),
            r.GetProperty("num_candidates").GetInt32(),
            D("t_preprocess_ms"), D("t_detect_ms"), D("t_segment_ms"), D("t_classify_ms"), D("t_total_ms"))
        {
            DecodeMs = D("t_decode_ms"),
            RoundTripMs = roundTripMs,
        };
    }

    public void Dispose() => _http.Dispose();
}

/// <summary>ESP32 모듈로 인식: PC가 가진 사진을 JPEG로 보내고 결과를 받는다</summary>
public sealed class Esp32Recognizer : IRecognizer
{
    private readonly Esp32Client _client;
    private readonly char _method;

    public Esp32Recognizer(string host, RecognitionMethod method)
    {
        _method = Esp32Client.MethodChar(method);
        _client = new Esp32Client(host);
        try { _client.Connect(); }
        catch (Exception ex)
        {
            _client.Dispose();
            throw new InvalidOperationException($"ESP32({host})에 연결할 수 없습니다: {ex.Message}");
        }
    }

    public Esp32Client Client => _client;
    public char MethodChar => _method;
    public string Name => $"{_client.Module} (Wi-Fi, lpr-core {_client.Core}, 방식 {_method})";
    public int MaxWidth => 640;
    public int MaxHeight => 480;

    public LprResult Recognize(Mat bgr)
    {
        Cv2.ImEncode(".jpg", bgr, out var jpg, new ImageEncodingParam(ImwriteFlags.JpegQuality, 90));
        return _client.RecognizeJpeg(jpg, _method);
    }

    public void Dispose() => _client.Dispose();
}

/// <summary>미리 인식 결과를 함께 주는 입력 (ESP32 카메라: 장치에서 찍고 바로 인식)</summary>
public interface IPrecomputedSource
{
    LprResult? LastResult { get; }
}

/// <summary>ESP32 보드 카메라 입력. 장치가 찍고 인식한 결과와 사진을 받아 온다</summary>
public sealed class Esp32CameraSource : IFrameSource, IPrecomputedSource
{
    private readonly Esp32Recognizer _rec;

    public Esp32CameraSource(Esp32Recognizer rec)
    {
        _rec = rec;
        if (!rec.Client.HasCamera) throw new InvalidOperationException("ESP32 카메라가 초기화되지 않았습니다 (부팅 로그 확인)");
        Name = $"{rec.Client.Module} 카메라";
    }

    public string Name { get; }
    public bool IsFinite => false;
    public int Count => 0;
    public LprResult? LastResult { get; private set; }

    public bool TryRead(out Mat frame, out string? fileName)
    {
        fileName = null;
        var (r, jpg) = _rec.Client.RecognizeCamera(_rec.MethodChar);
        LastResult = r;
        frame = Cv2.ImDecode(jpg, ImreadModes.Color);
        if (frame.Empty())
        {
            frame.Dispose();
            frame = new Mat();
            return false;
        }
        return true;
    }

    public void Dispose() { }
}
