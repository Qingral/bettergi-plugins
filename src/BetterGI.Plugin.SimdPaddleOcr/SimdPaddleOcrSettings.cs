namespace BetterGI.Plugin.SimdPaddleOcr;

/// <summary>
/// 推理使用的设备。
/// </summary>
public enum SimdOcrDevice
{
    /// <summary>
    /// CPU，默认。
    /// </summary>
    Cpu,

    /// <summary>
    /// 通过 Vulkan 使用 GPU，实验性。没有可用设备时由推理库改用 CPU。
    /// </summary>
    Gpu,
}

/// <summary>
/// 插件设置，保存在插件数据目录的 settings.json。
/// </summary>
public sealed class SimdPaddleOcrSettings
{
    /// <summary>
    /// CPU 线程数的上限，与推理库允许的最大值一致。
    /// </summary>
    public const int MaxCpuThreads = 16;

    /// <summary>
    /// 默认 CPU 线程数。自动时识别最快，但瞬间占用的核数明显多于内置 OCR，可能影响游戏；4 线程的占用与内置 OCR 接近。
    /// </summary>
    public const int DefaultCpuThreads = 4;

    /// <summary>
    /// 推理使用的设备。
    /// </summary>
    public SimdOcrDevice Device { get; set; } = SimdOcrDevice.Cpu;

    /// <summary>
    /// CPU 线程数，0 表示由推理库按处理器核数决定。
    /// </summary>
    public int CpuThreads { get; set; } = DefaultCpuThreads;
}
