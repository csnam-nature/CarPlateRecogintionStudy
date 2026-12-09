using System.Text.Json;

namespace LprApp;

/// <summary>앱 설정 (%APPDATA%\LprApp\settings.json). [설정 저장] 버튼으로 저장, 다음 실행 시 불러옴</summary>
public sealed class AppSettings
{
    public const string DefaultFolder = @"D:\Plate_images";

    public int Method { get; set; } = -1;          // -1: 모델 유무로 자동 (lprnet 있으면 B)
    public int Detector { get; set; }              // 0 고전 CV, 1 NN
    public int Input { get; set; }                 // 0 JPEG 폴더, 1 PC 카메라, 2 ESP32 카메라
    public int CameraIndex { get; set; }
    public string Folder { get; set; } = DefaultFolder;
    public int IntervalMs { get; set; } = 300;
    public int StableFrames { get; set; } = 3;
    public bool ShowCandidates { get; set; }
    public int Module { get; set; }                // 0 PC CPU, 1 ESP32 (Wi-Fi)
    public string Esp32Host { get; set; } = "192.168.4.1";

    public static string FilePath =>
        Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "LprApp", "settings.json");

    public static AppSettings Load()
    {
        try
        {
            if (File.Exists(FilePath))
                return JsonSerializer.Deserialize<AppSettings>(File.ReadAllText(FilePath)) ?? new AppSettings();
        }
        catch
        {
            // 손상된 설정 파일은 무시하고 기본값 사용
        }
        return new AppSettings();
    }

    public void Save()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(FilePath)!);
        File.WriteAllText(FilePath, JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true }));
    }
}
