using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;
using Lpr.Pc;
using OpenCvSharp;

// 사용법: lpr-bench <JPEG 폴더> [모델 경로] [결과.csv] [--det=검출기.onnx]
// 모델 파일명에 "lprnet"이 있으면 방식 B(LPRNet), .bin 이면 방식 C(HOG+SVM), 아니면 방식 A(분할+CNN)
// --det 를 주면 NN 번호판 검출기(kr-plate-detector)를 쓰고, 없으면 lpr-core 고전 CV 검출
string? detPath = args.FirstOrDefault(a => a.StartsWith("--det="))?.Substring(6);
args = args.Where(a => !a.StartsWith("--det=")).ToArray();
if (args.Length < 1)
{
    Console.WriteLine("사용법: lpr-bench <JPEG 폴더> [models/char_cnn.onnx] [result.csv] [--det=models/plate_kr_rtmdet_v4_dyn.onnx]");
    return 1;
}
Console.OutputEncoding = Encoding.UTF8;
string folder = args[0];
string model = args.Length > 1 ? args[1] : Path.Combine(AppContext.BaseDirectory, "models", "char_cnn.onnx");
string? csvPath = args.Length > 2 ? args[2] : null;

var plateRe = new Regex(@"\d{2,3}[가-힣]\d{4}");
var method = Path.GetFileName(model).Contains("lprnet", StringComparison.OrdinalIgnoreCase) ? RecognitionMethod.Sequence
    : model.EndsWith(".bin", StringComparison.OrdinalIgnoreCase) ? RecognitionMethod.HogSvm : RecognitionMethod.Segment;
using var engine = new LprEngine(model, method, detectorPath: detPath);
var files = Directory.GetFiles(folder, "*.jpg").Concat(Directory.GetFiles(folder, "*.jpeg")).OrderBy(f => f).ToList();
var sb = new StringBuilder("file,truth,result,match,conf,ev,pre_ms,detect_ms,segment_ms,classify_ms,total_ms\n");
int labeled = 0, correct = 0, found = 0;
var totals = new List<double>();
var sw = Stopwatch.StartNew();
foreach (var f in files)
{
    using var src = Cv2.ImRead(f, ImreadModes.Color);
    if (src.Empty()) continue;
    using var img = ImageUtil.FitTo(src, engine.MaxWidth, engine.MaxHeight);
    var r = engine.RecognizeBgr(img.Data, img.Width, img.Height, (int)img.Step());
    string truth = plateRe.Match(Path.GetFileNameWithoutExtension(f)).Value;
    bool match = r.Found && truth.Length > 0 && r.Text == truth;
    if (truth.Length > 0) labeled++;
    if (match) correct++;
    if (r.Found) found++;
    totals.Add(r.TotalMs);
    sb.Append($"{Path.GetFileName(f)},{truth},{(r.Found ? r.Text : "")},{(match ? 1 : 0)},{r.Confidence:F3},{(r.IsEv ? 1 : 0)},")
      .Append($"{r.PreprocessMs:F2},{r.DetectMs:F2},{r.SegmentMs:F2},{r.ClassifyMs:F2},{r.TotalMs:F2}\n");
}
totals.Sort();
double avg = totals.Count > 0 ? totals.Average() : 0;
double p95 = totals.Count > 0 ? totals[(int)(totals.Count * 0.95) - (totals.Count >= 20 ? 1 : 0)] : 0;
Console.WriteLine($"lpr-core {LprEngine.CoreVersion} | {LprEngine.ModuleName} | 방식 {method switch { RecognitionMethod.Sequence => "B (LPRNet)", RecognitionMethod.HogSvm => "C (HOG+SVM)", _ => "A (분할+CNN)" }} | 검출 {(engine.UsesNnDetector ? $"NN {engine.DetectorInput}" : "고전 CV")}");
Console.WriteLine($"이미지 {totals.Count}장, 인식 {found}장, 정답 일치 {correct}/{labeled} ({(labeled > 0 ? 100.0 * correct / labeled : 0):F1}%)");
Console.WriteLine($"처리시간 평균 {avg:F2} ms, p95 {p95:F2} ms (전체 경과 {sw.Elapsed.TotalSeconds:F1}s)");
if (csvPath != null)
{
    File.WriteAllText(csvPath, sb.ToString(), new UTF8Encoding(true));
    Console.WriteLine($"CSV 저장: {csvPath}");
}
return 0;
