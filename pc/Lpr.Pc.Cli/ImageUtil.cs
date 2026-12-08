using OpenCvSharp;

namespace Lpr.Pc;

public static class ImageUtil
{
    /// <summary>최대 크기보다 크면 비율 유지 축소 (복사본 반환)</summary>
    public static Mat FitTo(Mat src, int maxW, int maxH)
    {
        if (src.Width <= maxW && src.Height <= maxH) return src.Clone();
        double s = Math.Min((double)maxW / src.Width, (double)maxH / src.Height);
        var dst = new Mat();
        Cv2.Resize(src, dst, new Size((int)(src.Width * s), (int)(src.Height * s)), 0, 0, InterpolationFlags.Area);
        return dst;
    }
}
