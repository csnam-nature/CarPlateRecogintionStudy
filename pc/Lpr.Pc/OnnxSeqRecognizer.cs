using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Lpr.Pc;

/// <summary>LPRNet (models/lprnet.onnx) - 입력 [1,32,128,1] 0~1, 출력 [1,T,클래스+1] 확률 (마지막 = CTC blank)</summary>
public sealed class OnnxSeqRecognizer : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;

    public OnnxSeqRecognizer(string modelPath, int threads = 1)
    {
        var opt = new SessionOptions
        {
            IntraOpNumThreads = threads,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        };
        _session = new InferenceSession(modelPath, opt);
        _inputName = _session.InputMetadata.Keys.First();
        var dims = _session.OutputMetadata.Values.First().Dimensions;
        NumClassesWithBlank = dims[^1];
    }

    public int NumClassesWithBlank { get; }

    /// <summary>plate: 32*128 바이트 → probs: T*(클래스+1). 반환 T</summary>
    public unsafe int Recognize(byte* plate, float* probs, int maxT, int numClassesWithBlank)
    {
        int px = NativeMethods.SeqW * NativeMethods.SeqH;
        var input = new DenseTensor<float>(new[] { 1, NativeMethods.SeqH, NativeMethods.SeqW, 1 });
        var buf = input.Buffer.Span;
        for (int i = 0; i < px; i++) buf[i] = plate[i] / 255f;

        using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, input) });
        var output = results.First().AsTensor<float>();
        int t = Math.Min(output.Dimensions[1], maxT);
        int c = Math.Min(output.Dimensions[2], numClassesWithBlank);
        for (int i = 0; i < t; i++)
            for (int k = 0; k < numClassesWithBlank; k++)
                probs[i * numClassesWithBlank + k] = k < c ? output[0, i, k] : 0f;
        return t;
    }

    public void Dispose() => _session.Dispose();
}
