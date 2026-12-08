using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;
using Lpr.Pc;
using OpenCvSharp;
using OpenCvSharp.Extensions;

namespace LprApp;

/// <summary>영상 표출 + 인식 결과 + 성능 확인 화면</summary>
public sealed class MainForm : Form
{
    private static readonly Regex PlateRe = new(@"\d{2,3}[가-힣]\d{4}", RegexOptions.Compiled);

    // 상단 도구
    private readonly ComboBox _inputCombo = new() { DropDownStyle = ComboBoxStyle.DropDownList, Width = 130 };
    private readonly ComboBox _methodCombo = new() { DropDownStyle = ComboBoxStyle.DropDownList, Width = 150 };
    private readonly ComboBox _detCombo = new() { DropDownStyle = ComboBoxStyle.DropDownList, Width = 120 };
    private readonly NumericUpDown _camIndex = new() { Minimum = 0, Maximum = 9, Width = 45 };
    private readonly TextBox _folderBox = new() { Width = 300 };
    private readonly Button _browseBtn = new() { Text = "폴더...", AutoSize = true };
    private readonly NumericUpDown _intervalMs = new() { Minimum = 0, Maximum = 5000, Increment = 100, Value = 300, Width = 65 };
    private readonly Button _startBtn = new() { Text = "시작", AutoSize = true };
    private readonly Button _stopBtn = new() { Text = "정지", AutoSize = true, Enabled = false };
    private readonly Button _csvBtn = new() { Text = "CSV 저장", AutoSize = true };
    private readonly Button _clearBtn = new() { Text = "초기화", AutoSize = true };

    // 영상과 결과
    private readonly PictureBox _view = new() { Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom, BackColor = Color.Black };
    private readonly Label _plateLabel = new()
    {
        Dock = DockStyle.Top, Height = 70, Text = "-", TextAlign = ContentAlignment.MiddleCenter,
        Font = new Font("맑은 고딕", 26, FontStyle.Bold), BackColor = Color.White, BorderStyle = BorderStyle.FixedSingle,
    };
    private readonly Label _stats = new() { Dock = DockStyle.Fill, Font = new Font("맑은 고딕", 10), Padding = new Padding(6) };
    private readonly ListView _list = new()
    {
        Dock = DockStyle.Fill, View = View.Details, FullRowSelect = true, GridLines = true,
        Font = new Font("맑은 고딕", 9),
    };
    private readonly StatusStrip _status = new();
    private readonly ToolStripStatusLabel _statusText = new() { Text = "준비" };

    // 상태
    private IRecognizer? _recognizer;
    private CancellationTokenSource? _cts;
    private Task? _worker;
    private readonly RunStats _run = new();
    private string _lastCameraText = "";

    public MainForm()
    {
        Text = "차량번호판 인식 - 성능 확인";
        Width = 1280;
        Height = 860;
        StartPosition = FormStartPosition.CenterScreen;
        Font = new Font("맑은 고딕", 9);

        _inputCombo.Items.AddRange(new object[] { "JPEG 폴더", "PC 카메라" });
        _inputCombo.SelectedIndex = 0;
        _inputCombo.SelectedIndexChanged += (_, _) => UpdateInputUi();
        _methodCombo.Items.AddRange(new object[] { "A: 분할+CNN", "B: LPRNet" });
        _methodCombo.SelectedIndex = File.Exists(Path.Combine(AppContext.BaseDirectory, "models", "lprnet.onnx")) ? 1 : 0;
        _methodCombo.SelectedIndexChanged += (_, _) => { _recognizer?.Dispose(); _recognizer = null; };
        _detCombo.Items.AddRange(new object[] { "고전 CV", "NN (kr-plate)" });
        _detCombo.SelectedIndex = 0;
        _detCombo.SelectedIndexChanged += (_, _) => { _recognizer?.Dispose(); _recognizer = null; };
        _browseBtn.Click += (_, _) => BrowseFolder();
        _startBtn.Click += (_, _) => Start();
        _stopBtn.Click += (_, _) => Stop();
        _csvBtn.Click += (_, _) => SaveCsv();
        _clearBtn.Click += (_, _) => { _run.Reset(); _list.Items.Clear(); UpdateStats(null); };

        var tools = new FlowLayoutPanel { Dock = DockStyle.Top, Height = 40, Padding = new Padding(4), WrapContents = false };
        tools.Controls.AddRange(new Control[]
        {
            Lbl("방식"), _methodCombo, Lbl("검출"), _detCombo, Lbl("입력"), _inputCombo, Lbl("카메라"), _camIndex, Lbl("폴더"), _folderBox, _browseBtn,
            Lbl("간격(ms)"), _intervalMs, _startBtn, _stopBtn, _csvBtn, _clearBtn,
        });

        var right = new Panel { Dock = DockStyle.Fill };
        right.Controls.Add(_stats);
        right.Controls.Add(_plateLabel);

        var top = new SplitContainer { Dock = DockStyle.Fill, SplitterDistance = 860 };
        top.Panel1.Controls.Add(_view);
        top.Panel2.Controls.Add(right);

        var main = new SplitContainer { Dock = DockStyle.Fill, Orientation = Orientation.Horizontal, SplitterDistance = 540 };
        main.Panel1.Controls.Add(top);
        main.Panel2.Controls.Add(_list);

        foreach (var (name, w) in new[]
                 {
                     ("#", 45), ("파일", 210), ("정답", 95), ("인식", 95), ("일치", 45), ("신뢰도", 60), ("전기차", 55),
                     ("전처리", 60), ("검출", 60), ("분할", 60), ("분류", 60), ("전체(ms)", 70),
                 })
            _list.Columns.Add(name, w);

        _status.Items.Add(_statusText);
        Controls.Add(main);
        Controls.Add(tools);
        Controls.Add(_status);

        UpdateInputUi();
        UpdateStats(null);
        FormClosing += (_, _) =>
        {
            _cts?.Cancel();
            try { _worker?.Wait(3000); } catch { /* 취소 */ }
            _recognizer?.Dispose();
        };

        var defaultFolder = Path.Combine(AppContext.BaseDirectory, "samples");
        if (Directory.Exists(defaultFolder)) _folderBox.Text = defaultFolder;
    }

    private static Label Lbl(string t) => new() { Text = t, AutoSize = true, Padding = new Padding(0, 6, 0, 0) };

    private bool IsFolderMode => _inputCombo.SelectedIndex == 0;

    private void UpdateInputUi()
    {
        _folderBox.Enabled = _browseBtn.Enabled = _intervalMs.Enabled = IsFolderMode;
        _camIndex.Enabled = !IsFolderMode;
    }

    private void BrowseFolder()
    {
        using var dlg = new FolderBrowserDialog { Description = "번호판 사진(JPEG) 폴더 선택" };
        if (Directory.Exists(_folderBox.Text)) dlg.SelectedPath = _folderBox.Text;
        if (dlg.ShowDialog(this) == DialogResult.OK) _folderBox.Text = dlg.SelectedPath;
    }

    private IRecognizer GetRecognizer()
    {
        if (_recognizer != null) return _recognizer;
        var method = _methodCombo.SelectedIndex == 1 ? RecognitionMethod.Sequence : RecognitionMethod.Segment;
        _recognizer = new PcRecognizer(method, _detCombo.SelectedIndex == 1);
        return _recognizer;
    }

    private void Start()
    {
        IFrameSource source;
        try
        {
            var rec = GetRecognizer();
            source = IsFolderMode ? new FolderSource(_folderBox.Text) : new CameraSource((int)_camIndex.Value);
            _statusText.Text = $"{source.Name} → {rec.Name}";
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "시작 실패", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return;
        }

        _startBtn.Enabled = false;
        _stopBtn.Enabled = true;
        _inputCombo.Enabled = false;
        _methodCombo.Enabled = false;
        _detCombo.Enabled = false;
        var cts = new CancellationTokenSource();
        _cts = cts;
        int interval = (int)_intervalMs.Value;
        _worker = Task.Run(() => Loop(source, interval, cts), cts.Token);
    }

    /// <summary>정지 요청. 작업이 실제로 끝나면 OnWorkerFinished에서 시작 버튼을 다시 켠다.</summary>
    private void Stop()
    {
        _cts?.Cancel();
        _stopBtn.Enabled = false;
        _statusText.Text = "정지 중...";
    }

    private void OnWorkerFinished(CancellationTokenSource cts, bool completed)
    {
        // 이전 실행의 완료 알림이 새 실행에 영향을 주지 않도록 자기 실행일 때만 처리
        if (!ReferenceEquals(_cts, cts)) return;
        _cts = null;
        _worker = null;
        cts.Dispose();
        _startBtn.Enabled = true;
        _stopBtn.Enabled = false;
        _inputCombo.Enabled = true;
        _methodCombo.Enabled = true;
        _detCombo.Enabled = true;
        _statusText.Text = (completed ? "완료: " : "정지: ") + _run.Summary();
    }

    private void Loop(IFrameSource source, int intervalMs, CancellationTokenSource cts)
    {
        var token = cts.Token;
        var rec = _recognizer!;
        var fpsWatch = Stopwatch.StartNew();
        int fpsFrames = 0;
        double fps = 0;
        using (source)
        {
            while (!token.IsCancellationRequested)
            {
                if (!source.TryRead(out var raw, out var file))
                {
                    if (source.IsFinite) break;
                    Thread.Sleep(10);
                    continue;
                }
                using (raw)
                using (var img = ImageUtil.FitTo(raw, rec.MaxWidth, rec.MaxHeight))
                {
                    LprResult r;
                    try { r = rec.Recognize(img); }
                    catch (Exception ex)
                    {
                        BeginInvoke(() => _statusText.Text = "인식 오류: " + ex.Message);
                        continue;
                    }
                    fpsFrames++;
                    if (fpsWatch.ElapsedMilliseconds >= 1000)
                    {
                        fps = fpsFrames * 1000.0 / fpsWatch.ElapsedMilliseconds;
                        fpsFrames = 0;
                        fpsWatch.Restart();
                    }
                    var bmp = Overlay(img, r);
                    double fpsNow = fps;
                    BeginInvoke(() => ShowResult(bmp, r, file, fpsNow));
                }
                if (source.IsFinite && intervalMs > 0) token.WaitHandle.WaitOne(intervalMs); // 정지 시 즉시 깨어남
            }
        }
        bool completed = !token.IsCancellationRequested;
        if (IsHandleCreated) BeginInvoke(() => OnWorkerFinished(cts, completed));
    }

    private static Bitmap Overlay(Mat img, LprResult r)
    {
        var bmp = img.ToBitmap();
        if (r.NumCandidates == 0 && r.Chars.Length == 0) return bmp;
        using var g = Graphics.FromImage(bmp);
        g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
        var color = r.Found ? (r.IsEv ? Color.DeepSkyBlue : Color.Lime) : Color.Orange;
        using var pen = new Pen(color, 2);
        using var cpen = new Pen(Color.Yellow, 1);
        g.DrawRectangle(pen, r.Plate);
        foreach (var c in r.Chars) g.DrawRectangle(cpen, c);
        if (r.Found)
        {
            using var font = new Font("맑은 고딕", 16, FontStyle.Bold);
            string label = r.Text + (r.IsEv ? " (전기차)" : "");
            var size = g.MeasureString(label, font);
            float y = Math.Max(0, r.Plate.Y - size.Height - 2);
            using var bg = new SolidBrush(Color.FromArgb(180, 0, 0, 0));
            g.FillRectangle(bg, r.Plate.X, y, size.Width, size.Height);
            using var fg = new SolidBrush(color);
            g.DrawString(label, font, fg, r.Plate.X, y);
        }
        return bmp;
    }

    private void ShowResult(Bitmap bmp, LprResult r, string? file, double fps)
    {
        var old = _view.Image;
        _view.Image = bmp;
        old?.Dispose();

        string truth = file != null ? PlateRe.Match(Path.GetFileNameWithoutExtension(file)).Value : "";
        _run.Add(r, truth);
        _plateLabel.Text = r.Found ? r.Text : "-";
        _plateLabel.BackColor = r.Found ? (r.IsEv ? Color.LightSkyBlue : Color.White) : Color.Gainsboro;

        // 카메라 입력은 번호가 바뀔 때만 목록에 추가
        bool addRow = file != null || (r.Found && r.Text != _lastCameraText);
        if (file == null && r.Found) _lastCameraText = r.Text;
        if (addRow)
        {
            bool match = r.Found && truth.Length > 0 && r.Text == truth;
            var item = new ListViewItem(new[]
            {
                _run.Frames.ToString(), file != null ? Path.GetFileName(file) : DateTime.Now.ToString("HH:mm:ss.fff"),
                truth, r.Found ? r.Text : "", truth.Length == 0 ? "" : (match ? "O" : "X"),
                r.Confidence.ToString("F2"), r.IsEv ? "예" : "", r.PreprocessMs.ToString("F2"), r.DetectMs.ToString("F2"),
                r.SegmentMs.ToString("F2"), r.ClassifyMs.ToString("F2"), r.TotalMs.ToString("F2"),
            });
            if (truth.Length > 0 && !match) item.ForeColor = Color.Red;
            _list.Items.Add(item);
            item.EnsureVisible();
        }
        UpdateStats(r, fps);
    }

    private void UpdateStats(LprResult? r, double fps = 0)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"모듈: {_recognizer?.Name ?? "PC CPU"}");
        sb.AppendLine();
        if (r != null)
        {
            sb.AppendLine($"신뢰도      {r.Confidence:F2}");
            sb.AppendLine($"전기차      {(r.IsEv ? "예" : "아니오")}");
            sb.AppendLine($"후보 수     {r.NumCandidates}");
            sb.AppendLine();
            sb.AppendLine("[이번 프레임 처리시간 ms]");
            sb.AppendLine($"전처리   {r.PreprocessMs,7:F2}");
            sb.AppendLine($"검출     {r.DetectMs,7:F2}");
            sb.AppendLine($"분할     {r.SegmentMs,7:F2}");
            sb.AppendLine($"분류     {r.ClassifyMs,7:F2}");
            sb.AppendLine($"전체     {r.TotalMs,7:F2}");
            sb.AppendLine($"FPS      {fps,7:F1}");
            sb.AppendLine();
        }
        sb.AppendLine("[누적]");
        sb.AppendLine(_run.Summary().Replace(", ", "\n"));
        _stats.Text = sb.ToString();
    }

    private void SaveCsv()
    {
        using var dlg = new SaveFileDialog { Filter = "CSV|*.csv", FileName = $"lpr_result_{DateTime.Now:yyyyMMdd_HHmmss}.csv" };
        if (dlg.ShowDialog(this) != DialogResult.OK) return;
        var sb = new StringBuilder();
        sb.AppendLine(string.Join(",", _list.Columns.Cast<ColumnHeader>().Select(c => c.Text)));
        foreach (ListViewItem it in _list.Items)
            sb.AppendLine(string.Join(",", it.SubItems.Cast<ListViewItem.ListViewSubItem>().Select(s => s.Text.Replace(",", " "))));
        File.WriteAllText(dlg.FileName, sb.ToString(), new UTF8Encoding(true)); // Excel 한글용 BOM
        _statusText.Text = "CSV 저장: " + dlg.FileName;
    }
}

/// <summary>누적 통계</summary>
internal sealed class RunStats
{
    public int Frames;
    public int Found;
    public int Labeled;
    public int Correct;
    private double _sumTotal, _sumPre, _sumDet, _sumSeg, _sumCls, _maxTotal;

    public void Reset()
    {
        Frames = Found = Labeled = Correct = 0;
        _sumTotal = _sumPre = _sumDet = _sumSeg = _sumCls = _maxTotal = 0;
    }

    public void Add(LprResult r, string truth)
    {
        Frames++;
        if (r.Found) Found++;
        if (truth.Length > 0)
        {
            Labeled++;
            if (r.Found && r.Text == truth) Correct++;
        }
        _sumTotal += r.TotalMs;
        _sumPre += r.PreprocessMs;
        _sumDet += r.DetectMs;
        _sumSeg += r.SegmentMs;
        _sumCls += r.ClassifyMs;
        _maxTotal = Math.Max(_maxTotal, r.TotalMs);
    }

    public string Summary()
    {
        if (Frames == 0) return "처리 0장";
        string acc = Labeled > 0 ? $"정답 일치 {Correct}/{Labeled} ({100.0 * Correct / Labeled:F1}%)" : "정답 정보 없음";
        return $"처리 {Frames}장, 인식 {Found}장, {acc}, " +
               $"평균 전체 {_sumTotal / Frames:F2} ms (최대 {_maxTotal:F2}), " +
               $"평균 전처리 {_sumPre / Frames:F2} / 검출 {_sumDet / Frames:F2} / 분할 {_sumSeg / Frames:F2} / 분류 {_sumCls / Frames:F2} ms";
    }
}
