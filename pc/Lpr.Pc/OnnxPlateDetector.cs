using System.Drawing;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Lpr.Pc;

/// <summary>검출된 번호판 박스 (원본 이미지 좌표)</summary>
public readonly record struct PlateBox(float X1, float Y1, float X2, float Y2, float Score)
{
    public float Width => X2 - X1;
    public float Height => Y2 - Y1;
}

/// <summary>
/// 공개 한국 번호판 검출기 kr-plate-detector (RTMDet-tiny, Apache-2.0) ONNX 실행기.
/// https://huggingface.co/miraclenote78/kr-plate-detector 의 rtmdet_onnx.py 를 C#으로 옮긴 것.
/// 출력: cls_s8/16/32 [1,1,H,W], bbox_s8/16/32 [1,4,H,W] (l,t,r,b 거리).
/// 원본 모델은 입력 960x960 고정. models/make_dynamic_detector.py 로 동적 입력 모델을 만들면
/// inputWidth x inputHeight (예: 640x480)로 돌려 약 3배 빨라진다.
/// </summary>
public sealed class OnnxPlateDetector : IDisposable
{
    private static readonly float[] Mean = { 103.53f, 116.28f, 123.675f }; // BGR
    private static readonly float[] Std = { 57.375f, 57.12f, 58.395f };
    private static readonly int[] Strides = { 8, 16, 32 };

    private readonly InferenceSession _session;
    private readonly string _inputName;
    private readonly string[] _clsNames = { "cls_s8", "cls_s16", "cls_s32" };
    private readonly string[] _boxNames = { "bbox_s8", "bbox_s16", "bbox_s32" };

    public float ConfLarge { get; set; } = 0.25f;
    public float ConfTiny { get; set; } = 0.12f;
    public float TinyFrac { get; set; } = 0.06f;
    public float MinAspect { get; set; } = 2.0f;
    public float NmsIou { get; set; } = 0.6f;

    public int InputWidth { get; }
    public int InputHeight { get; }

    public OnnxPlateDetector(string modelPath, int inputWidth = 640, int inputHeight = 480, int threads = 0)
    {
        var opt = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
        if (threads > 0) opt.IntraOpNumThreads = threads;
        _session = new InferenceSession(modelPath, opt);
        _inputName = _session.InputMetadata.Keys.First();
        var dims = _session.InputMetadata[_inputName].Dimensions; // [1,3,H,W], 동적이면 -1
        InputHeight = dims[2] > 0 ? dims[2] : RoundUp32(inputHeight);
        InputWidth = dims[3] > 0 ? dims[3] : RoundUp32(inputWidth);
    }

    private static int RoundUp32(int v) => (v + 31) / 32 * 32;

    /// <summary>BGR24 이미지에서 번호판 박스 검출 (점수 내림차순)</summary>
    public unsafe List<PlateBox> Detect(IntPtr bgr, int width, int height, int stride)
    {
        int iw = InputWidth, ih = InputHeight;
        float r = Math.Min((float)iw / width, (float)ih / height);
        int nw = Math.Max(1, (int)MathF.Round(width * r)), nh = Math.Max(1, (int)MathF.Round(height * r));

        // keep-ratio 리사이즈(쌍선형) + 114 패딩 + 정규화, NCHW
        var input = new DenseTensor<float>(new[] { 1, 3, ih, iw });
        var buf = input.Buffer.Span;
        int plane = ih * iw;
        float pad0 = (114 - Mean[0]) / Std[0], pad1 = (114 - Mean[1]) / Std[1], pad2 = (114 - Mean[2]) / Std[2];
        byte* src = (byte*)bgr;
        float sx = (float)width / nw, sy = (float)height / nh;
        for (int y = 0; y < ih; y++)
        {
            float fy = (y + 0.5f) * sy - 0.5f;
            int y0 = Math.Clamp((int)MathF.Floor(fy), 0, height - 1), y1 = Math.Min(y0 + 1, height - 1);
            float wy = Math.Clamp(fy - y0, 0f, 1f);
            for (int x = 0; x < iw; x++)
            {
                int o = y * iw + x;
                if (x >= nw || y >= nh)
                {
                    buf[o] = pad0; buf[plane + o] = pad1; buf[2 * plane + o] = pad2;
                    continue;
                }
                float fx = (x + 0.5f) * sx - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, width - 1), x1 = Math.Min(x0 + 1, width - 1);
                float wx = Math.Clamp(fx - x0, 0f, 1f);
                byte* p00 = src + y0 * stride + x0 * 3, p01 = src + y0 * stride + x1 * 3;
                byte* p10 = src + y1 * stride + x0 * 3, p11 = src + y1 * stride + x1 * 3;
                for (int c = 0; c < 3; c++)
                {
                    float v = (p00[c] * (1 - wx) + p01[c] * wx) * (1 - wy) + (p10[c] * (1 - wx) + p11[c] * wx) * wy;
                    buf[c * plane + o] = (v - Mean[c]) / Std[c];
                }
            }
        }

        using var outs = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, input) });
        var map = outs.ToDictionary(o => o.Name, o => o.AsTensor<float>());

        var cand = new List<PlateBox>();
        float thr = ConfTiny;
        float logitThr = MathF.Log(thr / (1 - thr));
        for (int s = 0; s < 3; s++)
        {
            var cls = map[_clsNames[s]];
            var box = map[_boxNames[s]];
            int gh = cls.Dimensions[2], gw = cls.Dimensions[3], stp = Strides[s];
            for (int gy = 0; gy < gh; gy++)
                for (int gx = 0; gx < gw; gx++)
                {
                    float logit = cls[0, 0, gy, gx];
                    if (logit < logitThr) continue;
                    float score = 1f / (1f + MathF.Exp(-logit));
                    float px = gx * stp, py = gy * stp;
                    cand.Add(new PlateBox(
                        (px - box[0, 0, gy, gx]) / r, (py - box[0, 1, gy, gx]) / r,
                        (px + box[0, 2, gy, gx]) / r, (py + box[0, 3, gy, gx]) / r, score));
                }
        }

        cand.Sort((a, b) => b.Score.CompareTo(a.Score));
        var result = new List<PlateBox>();
        var kept = new List<PlateBox>();
        foreach (var c in cand)
        {
            if (kept.Any(k => Iou(k, c) > NmsIou)) continue;
            kept.Add(c);
            if (c.Height <= 0 || c.Width / c.Height < MinAspect) continue; // 비율 필터
            float th = c.Width / width < TinyFrac ? ConfTiny : ConfLarge;   // 크기 조건부 문턱
            if (c.Score >= th) result.Add(c);
        }
        return result;
    }

    private static float Iou(PlateBox a, PlateBox b)
    {
        float ix = Math.Max(0, Math.Min(a.X2, b.X2) - Math.Max(a.X1, b.X1));
        float iy = Math.Max(0, Math.Min(a.Y2, b.Y2) - Math.Max(a.Y1, b.Y1));
        float inter = ix * iy;
        float u = a.Width * a.Height + b.Width * b.Height - inter;
        return u <= 0 ? 0 : inter / u;
    }

    public void Dispose() => _session.Dispose();
}
