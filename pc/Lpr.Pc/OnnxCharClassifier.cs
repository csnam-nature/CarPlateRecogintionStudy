using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Lpr.Pc;

/// <summary>글자 분류 CNN (models/char_cnn.onnx) - 입력 [n,32,32,1] 0~1, 출력 [n,클래스] 확률</summary>
public sealed class OnnxCharClassifier : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;

    public OnnxCharClassifier(string modelPath, int threads = 1)
    {
        var opt = new SessionOptions
        {
            IntraOpNumThreads = threads,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
        };
        _session = new InferenceSession(modelPath, opt);
        _inputName = _session.InputMetadata.Keys.First();
        NumClasses = _session.OutputMetadata.Values.First().Dimensions[^1];
    }

    public int NumClasses { get; }

    /// <summary>chars: n*32*32 바이트(글자=255) → probs: n*NumClasses</summary>
    public unsafe void Classify(byte* chars, int n, float* probs, int numClasses)
    {
        const int px = NativeMethods.CharSize * NativeMethods.CharSize;
        var input = new DenseTensor<float>(new[] { n, NativeMethods.CharSize, NativeMethods.CharSize, 1 });
        var buf = input.Buffer.Span;
        for (int i = 0; i < n * px; i++) buf[i] = chars[i] / 255f;

        using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, input) });
        var output = results.First().AsTensor<float>();
        int nc = Math.Min(numClasses, NumClasses);
        for (int i = 0; i < n; i++)
            for (int k = 0; k < numClasses; k++)
                probs[i * numClasses + k] = k < nc ? output[i, k] : 0f;
    }

    public void Dispose() => _session.Dispose();
}
