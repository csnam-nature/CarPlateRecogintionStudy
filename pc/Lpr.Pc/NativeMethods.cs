using System.Runtime.InteropServices;

namespace Lpr.Pc;

/// <summary>lpr-core C API (core/include/lpr_core.h) 바인딩</summary>
internal static unsafe class NativeMethods
{
    private const string Lib = "lprcore";

    public const int CharSize = 32;
    public const int MaxChars = 10;
    public const int MaxText = 48;
    public const int SeqW = 128;
    public const int SeqH = 32;

    public enum Format
    {
        Gray8 = 0,
        Bgr24 = 1,
        Rgb24 = 2,
        Rgb565 = 3,
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct LprImage
    {
        public IntPtr Data;
        public int Width;
        public int Height;
        public int Stride;
        public int Format;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct LprRect
    {
        public int X, Y, W, H;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate int ClassifyFn(IntPtr user, byte* chars, int n, float* probs, int numClasses);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate long NowUsFn();

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate int SeqFn(IntPtr user, byte* plate, float* probs, int maxT, int numClassesWithBlank);

    [StructLayout(LayoutKind.Sequential)]
    public struct LprConfig
    {
        public int MaxWidth;
        public int MaxHeight;
        public int MaxCandidates;
        public float MinConfidence;
        public IntPtr Classify;
        public IntPtr ClassifyUser;
        public IntPtr NowUs;
        public int Method;
        public IntPtr Seq;
        public IntPtr SeqUser;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct LprResult
    {
        public int Found;
        public fixed byte Text[MaxText];
        public float Confidence;
        public int IsEv;
        public LprRect Plate;
        public int NumChars;
        public fixed int Chars[MaxChars * 4];
        public int NumCandidates;
        public long TPreprocessUs;
        public long TDetectUs;
        public long TSegmentUs;
        public long TClassifyUs;
        public long TTotalUs;
    }

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern void lpr_default_config(out LprConfig cfg);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr lpr_create(ref LprConfig cfg);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern void lpr_destroy(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int lpr_recognize(IntPtr ctx, ref LprImage img, out LprResult result);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int lpr_num_classes();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr lpr_class_label(int idx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int lpr_last_chars(IntPtr ctx, out IntPtr chars);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int lpr_last_plate(IntPtr ctx, out IntPtr plate);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr lpr_version();

    // 방식 C: HOG + 선형 SVM (딥러닝 없음)
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr lpr_hog_load_mem(byte[] data, UIntPtr size);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern void lpr_hog_free(IntPtr model);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern int lpr_hog_num_classes(IntPtr model);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    public static extern unsafe int lpr_hog_classify(IntPtr model, byte* chars, int n, float* probs, int numClasses);
}
