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
    private readonly ComboBox _methodCombo = new() { DropDownStyle = ComboBoxStyle.DropDownList, Width = 170 };
    private readonly ComboBox _moduleCombo = new() { DropDownStyle = ComboBoxStyle.DropDownList, Width = 120 };
    private readonly TextBox _espHost = new() { Width = 120, Text = "192.168.4.1" };
    private readonly ComboBox _detCombo = new() { DropDownStyle = ComboBoxStyle.DropDownList, Width = 120 };
    private readonly NumericUpDown _camIndex = new() { Minimum = 0, Maximum = 9, Width = 45 };
    private readonly TextBox _folderBox = new() { Width = 260 };
    private readonly Button _browseBtn = new() { Text = "폴더...", AutoSize = true };
    private readonly NumericUpDown _intervalMs = new() { Minimum = 0, Maximum = 5000, Increment = 100, Value = 300, Width = 65 };
    private readonly Button _startBtn = new() { Text = "시작", AutoSize = true };
    private readonly Button _stopBtn = new() { Text = "정지", AutoSize = true, Enabled = false };
    private readonly Button _csvBtn = new() { Text = "CSV 저장", AutoSize = true };
    private readonly Button _clearBtn = new() { Text = "초기화", AutoSize = true };
    private readonly Button _saveBtn = new() { Text = "설정 저장", AutoSize = true };
    private readonly CheckBox _showCand = new() { Text = "미인식 후보 표시", AutoSize = true, Padding = new Padding(0, 4, 0, 0) };
    private readonly NumericUpDown _stableN = new() { Minimum = 1, Maximum = 10, Value = 3, Width = 45 };

    // 영상과 결과: 왼쪽 원본, 오른쪽 검출 결과
    private readonly PictureBox _srcView = new() { Dock = DockStyle.Fill, SizeMode = PictureBoxSizeMode.Zoom, BackColor = Color.Black };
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
        // 첫 화면은 일반 창: 작업 영역의 90% 이내에서 1500x950
        var wa = Screen.PrimaryScreen?.WorkingArea ?? new Rectangle(0, 0, 1600, 1000);
        Width = Math.Min(1500, (int)(wa.Width * 0.9));
        Height = Math.Min(950, (int)(wa.Height * 0.9));
        MinimumSize = new System.Drawing.Size(1280, 720);
        StartPosition = FormStartPosition.CenterScreen;
        Font = new Font("맑은 고딕", 9);

        _inputCombo.Items.AddRange(new object[] { "JPEG 폴더", "PC 카메라", "ESP32 카메라" });
        _moduleCombo.Items.AddRange(new object[] { "PC CPU", "ESP32 (Wi-Fi)" });
        _moduleCombo.SelectedIndex = 0;
        _moduleCombo.SelectedIndexChanged += (_, _) => { _recognizer?.Dispose(); _recognizer = null; UpdateInputUi(); };
        _espHost.TextChanged += (_, _) => { _recognizer?.Dispose(); _recognizer = null; };
        _inputCombo.SelectedIndex = 0;
        _inputCombo.SelectedIndexChanged += (_, _) => UpdateInputUi();
        _methodCombo.Items.AddRange(new object[] { "A: 분할+CNN", "B: LPRNet", "C: HOG+SVM (비딥러닝)", "D: PaddleOCR (PC 전용)" });
        _methodCombo.SelectedIndex = File.Exists(Path.Combine(AppContext.BaseDirectory, "models", "lprnet.onnx")) ? 1 : 0;
        _methodCombo.SelectedIndexChanged += (_, _) => { _recognizer?.Dispose(); _recognizer = null; };
        _detCombo.Items.AddRange(new object[] { "고전 CV", "NN (kr-plate)" });
        _detCombo.SelectedIndex = 0;
        _detCombo.SelectedIndexChanged += (_, _) => { _recognizer?.Dispose(); _recognizer = null; };
        _browseBtn.Click += (_, _) => BrowseFolder();
        _startBtn.Click += (_, _) => Start();
        _stopBtn.Click += (_, _) => Stop();
        _csvBtn.Click += (_, _) => SaveCsv();
        _clearBtn.Click += (_, _) => ClearList();
        _saveBtn.Click += (_, _) => SaveSettings();
        _list.SelectedIndexChanged += (_, _) => ShowSelectedRow();

        // 상단: [설정] 그룹(2줄) + [실행] 그룹(버튼)
        var row1 = Row(Lbl("모듈"), _moduleCombo, Lbl("ESP32 주소"), _espHost, Lbl("방식"), _methodCombo, Lbl("검출"), _detCombo, Lbl("입력"), _inputCombo);
        var row2 = Row(Lbl("카메라"), _camIndex, Lbl("폴더"), _folderBox, _browseBtn, Lbl("간격(ms)"), _intervalMs, Lbl("카메라 확정(연속 프레임)"), _stableN, _showCand, _saveBtn);
        var settingsRows = new TableLayoutPanel { Dock = DockStyle.Fill, RowCount = 2, ColumnCount = 1 };
        settingsRows.RowStyles.Add(new RowStyle(SizeType.Percent, 50));
        settingsRows.RowStyles.Add(new RowStyle(SizeType.Percent, 50));
        settingsRows.Controls.Add(row1, 0, 0);
        settingsRows.Controls.Add(row2, 0, 1);
        var settingsGroup = new GroupBox { Text = "설정", Dock = DockStyle.Fill, Padding = new Padding(6, 2, 6, 2) };
        settingsGroup.Controls.Add(settingsRows);

        foreach (var b in new[] { _startBtn, _stopBtn, _csvBtn, _clearBtn })
        {
            b.AutoSize = false;
            b.Size = new System.Drawing.Size(90, 30);
            b.Margin = new Padding(3);
        }
        _startBtn.Font = new Font(Font, FontStyle.Bold);
        var runGrid = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 2, RowCount = 2 };
        runGrid.Controls.Add(_startBtn, 0, 0);
        runGrid.Controls.Add(_stopBtn, 1, 0);
        runGrid.Controls.Add(_csvBtn, 0, 1);
        runGrid.Controls.Add(_clearBtn, 1, 1);
        var runGroup = new GroupBox { Text = "실행", Dock = DockStyle.Fill, Padding = new Padding(6, 2, 6, 2) };
        runGroup.Controls.Add(runGrid);

        var tools = new TableLayoutPanel { Dock = DockStyle.Top, Height = 100, ColumnCount = 2, RowCount = 1, Padding = new Padding(4, 2, 4, 2) };
        tools.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
        tools.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 220));
        tools.Controls.Add(settingsGroup, 0, 0);
        tools.Controls.Add(runGroup, 1, 0);

        var right = new Panel { Dock = DockStyle.Fill };
        right.Controls.Add(_stats);
        right.Controls.Add(_plateLabel);

        // 원본 | 검출 결과 | 번호·성능 (3열)
        var views = new TableLayoutPanel { Dock = DockStyle.Fill, ColumnCount = 3, RowCount = 2 };
        views.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        views.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 50));
        views.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, 340));
        views.RowStyles.Add(new RowStyle(SizeType.Absolute, 26));
        views.RowStyles.Add(new RowStyle(SizeType.Percent, 100));
        views.Controls.Add(ViewTitle("원본 이미지"), 0, 0);
        views.Controls.Add(ViewTitle("검출 결과 (번호판·글자 영역)"), 1, 0);
        views.Controls.Add(ViewTitle("인식 번호 / 성능"), 2, 0);
        views.Controls.Add(_srcView, 0, 1);
        views.Controls.Add(_view, 1, 1);
        views.Controls.Add(right, 2, 1);

        var main = new SplitContainer { Dock = DockStyle.Fill, Orientation = Orientation.Horizontal };
        main.Panel1.Controls.Add(views);
        main.Panel2.Controls.Add(_list);
        Shown += (_, _) => main.SplitterDistance = Math.Max(200, (int)(main.Height * 0.62));

        foreach (var (name, w) in new[]
                 {
                     ("#", 45), ("파일", 210), ("정답", 95), ("인식", 95), ("일치", 45), ("신뢰도", 60), ("전기차", 55),
                     ("전처리", 60), ("검출", 60), ("분할", 60), ("분류", 60), ("전체(ms)", 70), ("디코딩", 60), ("왕복(ms)", 70),
                 })
            _list.Columns.Add(name, w);

        Shown += (_, _) => FitColumns();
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

        LoadSettings();
    }

    private static Label ViewTitle(string t) => new()
    {
        Text = t, Dock = DockStyle.Fill, TextAlign = ContentAlignment.MiddleCenter,
        Font = new Font("맑은 고딕", 10, FontStyle.Bold), BackColor = Color.FromArgb(230, 230, 235),
    };

    private static int Clamp(int v, int max) => Math.Clamp(v, 0, max);

    private void LoadSettings()
    {
        var st = AppSettings.Load();
        if (st.Method >= 0) _methodCombo.SelectedIndex = Clamp(st.Method, _methodCombo.Items.Count - 1);
        _detCombo.SelectedIndex = Clamp(st.Detector, _detCombo.Items.Count - 1);
        _inputCombo.SelectedIndex = Clamp(st.Input, _inputCombo.Items.Count - 1);
        _camIndex.Value = Math.Clamp(st.CameraIndex, (int)_camIndex.Minimum, (int)_camIndex.Maximum);
        _folderBox.Text = string.IsNullOrWhiteSpace(st.Folder) ? AppSettings.DefaultFolder : st.Folder;
        _intervalMs.Value = Math.Clamp(st.IntervalMs, (int)_intervalMs.Minimum, (int)_intervalMs.Maximum);
        _stableN.Value = Math.Clamp(st.StableFrames, (int)_stableN.Minimum, (int)_stableN.Maximum);
        _showCand.Checked = st.ShowCandidates;
        _moduleCombo.SelectedIndex = Clamp(st.Module, _moduleCombo.Items.Count - 1);
        if (!string.IsNullOrWhiteSpace(st.Esp32Host)) _espHost.Text = st.Esp32Host;
        UpdateInputUi();
    }

    private void SaveSettings()
    {
        var st = new AppSettings
        {
            Method = _methodCombo.SelectedIndex,
            Detector = _detCombo.SelectedIndex,
            Input = _inputCombo.SelectedIndex,
            CameraIndex = (int)_camIndex.Value,
            Folder = _folderBox.Text.Trim(),
            IntervalMs = (int)_intervalMs.Value,
            StableFrames = (int)_stableN.Value,
            ShowCandidates = _showCand.Checked,
            Module = _moduleCombo.SelectedIndex,
            Esp32Host = _espHost.Text.Trim(),
        };
        try
        {
            st.Save();
            _statusText.Text = "설정 저장: " + AppSettings.FilePath;
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, ex.Message, "설정 저장 실패", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private static FlowLayoutPanel Row(params Control[] controls)
    {
        var p = new FlowLayoutPanel { Dock = DockStyle.Fill, WrapContents = false, Margin = Padding.Empty };
        p.Controls.AddRange(controls);
        return p;
    }

    private static Label Lbl(string t) => new() { Text = t, AutoSize = true, Padding = new Padding(0, 6, 0, 0) };

    private bool IsFolderMode => _inputCombo.SelectedIndex == 0;
    private bool IsEsp32 => _moduleCombo.SelectedIndex == 1;

    private void UpdateInputUi()
    {
        _folderBox.Enabled = _browseBtn.Enabled = _intervalMs.Enabled = IsFolderMode;
        _camIndex.Enabled = _inputCombo.SelectedIndex == 1;
        _espHost.Enabled = IsEsp32;
        _detCombo.Enabled = !IsEsp32;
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
        var method = (RecognitionMethod)_methodCombo.SelectedIndex;
        _recognizer = IsEsp32
            ? new Esp32Recognizer(_espHost.Text, method)
            : new PcRecognizer(method, _detCombo.SelectedIndex == 1);
        return _recognizer;
    }

    private void Start()
    {
        IFrameSource source;
        try
        {
            var rec = GetRecognizer();
            source = _inputCombo.SelectedIndex switch
            {
                0 => new FolderSource(_folderBox.Text),
                1 => new CameraSource((int)_camIndex.Value),
                _ => rec is Esp32Recognizer esp ? new Esp32CameraSource(esp)
                    : throw new InvalidOperationException("ESP32 카메라 입력은 모듈을 'ESP32 (Wi-Fi)'로 고른 뒤 사용하세요"),
            };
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
        _moduleCombo.Enabled = false;
        _espHost.Enabled = false;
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
        _moduleCombo.Enabled = true;
        UpdateInputUi();
        _statusText.Text = (completed ? "완료: " : "정지: ") + _run.Summary();
        FitColumns();
    }

    private void Loop(IFrameSource source, int intervalMs, CancellationTokenSource cts)
    {
        var token = cts.Token;
        var rec = _recognizer!;
        var fpsWatch = Stopwatch.StartNew();
        string stableText = "";
        int stableCount = 0, stableNeed = (int)_stableN.Value;
        bool showCand = _showCand.Checked;
        int fpsFrames = 0;
        double fps = 0;
        using (source)
        {
            while (!token.IsCancellationRequested)
            {
                Mat raw;
                string? file;
                bool got;
                try { got = source.TryRead(out raw, out file); }
                catch (Exception ex)
                {
                    BeginInvoke(() => _statusText.Text = "입력 오류: " + ex.Message);
                    token.WaitHandle.WaitOne(1000);
                    continue;
                }
                if (!got)
                {
                    if (source.IsFinite) break;
                    Thread.Sleep(10);
                    continue;
                }
                using (raw)
                using (var img = ImageUtil.FitTo(raw, rec.MaxWidth, rec.MaxHeight))
                {
                    LprResult r;
                    try { r = source is IPrecomputedSource pre && pre.LastResult != null ? pre.LastResult : rec.Recognize(img); }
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
                    // 카메라: 같은 번호가 연속 N프레임 나와야 확정 (한두 프레임 오인식 제거)
                    if (file == null)
                    {
                        if (r.Found && r.Text == stableText) stableCount++;
                        else { stableText = r.Found ? r.Text : ""; stableCount = r.Found ? 1 : 0; }
                        if (r.Found && stableCount < stableNeed) r = r with { Found = false };
                    }
                    var src = img.ToBitmap();
                    var bmp = Overlay(img, r, showCand);
                    double fpsNow = fps;
                    BeginInvoke(() => ShowResult(src, bmp, r, file, fpsNow));
                }
                if (source.IsFinite && intervalMs > 0) token.WaitHandle.WaitOne(intervalMs); // 정지 시 즉시 깨어남
            }
        }
        bool completed = !token.IsCancellationRequested;
        if (IsHandleCreated) BeginInvoke(() => OnWorkerFinished(cts, completed));
    }

    private static Bitmap Overlay(Mat img, LprResult r, bool showCandidate) => Overlay(img.ToBitmap(), r, showCandidate);

    /// <summary>bmp 위에 번호판·글자 영역과 인식 번호를 그린다 (bmp를 그대로 반환)</summary>
    /// <remarks>주황 박스 = 번호판 후보로 검사했지만 번호를 읽지 못한(또는 카메라에서 아직 확정 안 된) 영역</remarks>
    private static Bitmap Overlay(Bitmap bmp, LprResult r, bool showCandidate)
    {
        if (r.NumCandidates == 0 && r.Chars.Length == 0) return bmp;
        if (!r.Found && (!showCandidate || r.Plate.Width <= 0)) return bmp;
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

    private void SetImages(Bitmap? src, Bitmap? det)
    {
        var o1 = _srcView.Image;
        var o2 = _view.Image;
        _srcView.Image = src;
        _view.Image = det;
        if (o1 != null && !_snapshots.Contains(o1)) o1.Dispose();
        if (o2 != null) o2.Dispose();
    }

    private void ShowResult(Bitmap src, Bitmap bmp, LprResult r, string? file, double fps)
    {
        SetImages(src, bmp);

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
                r.DecodeMs > 0 ? r.DecodeMs.ToString("F2") : "", r.RoundTripMs > 0 ? r.RoundTripMs.ToString("F2") : "",
            });
            if (truth.Length > 0 && !match) item.ForeColor = Color.Red;
            // 끝나거나 정지한 뒤 목록에서 골라 다시 보기 위한 정보 (카메라는 원본 프레임 보관)
            Bitmap? snap = null;
            if (file == null)
            {
                snap = new Bitmap(src);
                _snapshots.Add(snap);
            }
            item.Tag = new RowData(file, snap, r, fps);
            _list.Items.Add(item);
            item.EnsureVisible();
            if (_list.Items.Count <= 3 || _list.Items.Count % 50 == 0) FitColumns();
        }
        UpdateStats(r, fps);
    }

    /// <summary>목록 열 너비를 제목과 내용 중 넓은 쪽에 맞춤 (잘림 방지)</summary>
    private void FitColumns()
    {
        _list.BeginUpdate();
        foreach (ColumnHeader col in _list.Columns)
        {
            int header = TextRenderer.MeasureText(col.Text, _list.Font).Width + 18;
            int content = header;
            if (_list.Items.Count > 0)
            {
                col.Width = -1; // 내용에 맞춤
                content = col.Width;
            }
            col.Width = Math.Max(Math.Max(header, content) + 8, 50);
        }
        _list.EndUpdate();
    }

    private sealed record RowData(string? File, Bitmap? Snapshot, LprResult Result, double Fps);

    private readonly HashSet<Image> _snapshots = new();

    private bool IsRunning => _cts != null;

    /// <summary>실행 중이 아닐 때 목록에서 고른 행의 원본·검출 결과·성능을 다시 표시</summary>
    private void ShowSelectedRow()
    {
        if (IsRunning || _list.SelectedItems.Count == 0) return;
        if (_list.SelectedItems[0].Tag is not RowData d) return;
        Bitmap src;
        try
        {
            if (d.Snapshot != null) src = new Bitmap(d.Snapshot);
            else
            {
                using var raw = Cv2.ImDecode(File.ReadAllBytes(d.File!), ImreadModes.Color);
                if (raw.Empty()) throw new IOException("이미지를 읽을 수 없습니다");
                int mw = _recognizer?.MaxWidth ?? 640, mh = _recognizer?.MaxHeight ?? 480;
                using var img = ImageUtil.FitTo(raw, mw, mh);
                src = img.ToBitmap();
            }
        }
        catch (Exception ex)
        {
            _statusText.Text = "이미지 열기 실패: " + ex.Message;
            return;
        }
        var det = Overlay(new Bitmap(src), d.Result, _showCand.Checked);
        SetImages(src, det);
        var r = d.Result;
        _plateLabel.Text = r.Found ? r.Text : "-";
        _plateLabel.BackColor = r.Found ? (r.IsEv ? Color.LightSkyBlue : Color.White) : Color.Gainsboro;
        UpdateStats(r, d.Fps);
        _statusText.Text = "선택: " + (d.File != null ? Path.GetFileName(d.File) : _list.SelectedItems[0].SubItems[1].Text);
    }

    private void ClearList()
    {
        _run.Reset();
        _list.Items.Clear();
        SetImages(null, null);
        foreach (var b in _snapshots) b.Dispose();
        _snapshots.Clear();
        _plateLabel.Text = "-";
        _plateLabel.BackColor = Color.White;
        UpdateStats(null);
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
            if (r.DecodeMs > 0) sb.AppendLine($"JPEG디코딩 {r.DecodeMs,5:F2}  (장치 안, 전체에 미포함)");
            if (r.RoundTripMs > 0) sb.AppendLine($"왕복     {r.RoundTripMs,7:F2}  (전송+디코딩+인식)");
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
