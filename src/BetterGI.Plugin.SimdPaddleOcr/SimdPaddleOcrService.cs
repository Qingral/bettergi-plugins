using System;
using System.IO;
using System.Linq;
using System.Text;
using BetterGenshinImpact.Core.Plugins;
using BetterGenshinImpact.Core.Recognition.OCR;
using BetterGenshinImpact.Core.Recognition.ONNX;
using Microsoft.Extensions.Logging;
using OpenCvSharp;
using Sdcb.SimdPaddleOCR;
using HostModels = BetterGenshinImpact.Core.Recognition.OCR.Paddle.PaddleOcrService.PaddleOcrModelType;

namespace BetterGI.Plugin.SimdPaddleOcr;

/// <summary>
/// 用 SimdPaddleOCR 运行主程序内置的 PP-OCRv6 模型，实现标识为 simd_paddle_ocr.model。
/// 模型和字典读取主程序的文件，检测参数与主程序内置的 OCR 一致，只有推理引擎不同。
/// https://github.com/sdcb/SimdPaddleOCR
/// </summary>
/// <remarks>
/// 推理库本身线程安全，每次调用使用独立的会话，因此这里不加锁。
/// </remarks>
[PluggableImpl("model", "PP-OCRv6（SimdPaddleOCR）", Description = "用纯 C# 推理引擎运行内置的 PP-OCRv6 模型，运行设备在插件设置中选择。")]
public sealed class SimdPaddleOcrService : IOcrService, IDisposable
{
    /// <summary>
    /// 整图识别时丢弃置信度低于该值的文字，与主程序相同。
    /// </summary>
    private const float DropScore = 0.5f;

    /// <summary>
    /// 检测与识别流程，包含两个模型。
    /// </summary>
    private readonly PaddleOcrAll _ocr;

    /// <summary>
    /// 按插件设置加载模型并预热。
    /// </summary>
    /// <param name="sessions">
    /// 主程序的推理会话工厂。本实现不使用，但“硬件加速”页的验证和测速会用它创建独立实例，构造函数必须能接收。
    /// </param>
    /// <param name="plugin">插件上下文，用于读取设置和写日志。</param>
    public SimdPaddleOcrService(BgiOnnxSessionFactory sessions, IPluginContext plugin)
    {
        var settings = plugin.Settings.Load<SimdPaddleOcrSettings>();
        _ocr = Load(settings);
        try
        {
            Warmup();
        }
        catch
        {
            _ocr.Dispose();
            throw;
        }

        plugin.Logger.LogInformation("SimdPaddleOCR 已加载，设备 {Device}，CPU 线程数 {Threads}",
            settings.Device == SimdOcrDevice.Gpu ? "GPU（Vulkan）" : "CPU",
            settings.CpuThreads == 0 ? "自动" : settings.CpuThreads);
    }

    /// <inheritdoc />
    public string Ocr(Mat mat) => OcrResult(mat).Text;

    /// <inheritdoc />
    public string OcrWithoutDetector(Mat mat) => OcrResultWithoutDetector(mat).Text;

    /// <inheritdoc />
    public OcrRecognizerResult OcrResultWithoutDetector(Mat mat)
    {
        if (mat.Empty())
        {
            throw new ArgumentException("文字图像为空。", nameof(mat));
        }

        // 推理库会把宽度补到 32 的倍数，主程序不补，两者偶尔有标点、空格上的差异。
        // 对比过先拉伸或用边缘像素补齐再识别，与主程序的差异都更大，因此直接交给推理库处理
        using var converted = ToBgr(mat);
        var line = converted ?? mat;
        var result = _ocr.Recognizer.Recognize(Pixels(line), line.Width, line.Height, (int)line.Step());
        return new OcrRecognizerResult(result.Text, result.Score);
    }

    /// <inheritdoc />
    public OcrRecognizerResult[] OcrResultLinesWithoutDetector(Mat[] lines)
        => lines.Select(OcrResultWithoutDetector).ToArray();

    /// <inheritdoc />
    public OcrResult OcrResult(Mat mat)
    {
        using var converted = ToBgr(mat);
        var image = converted ?? mat;
        // 推理库已按从上到下、从左到右的顺序返回文字行
        var result = _ocr.Run(Pixels(image), image.Width, image.Height, (int)image.Step());
        return new OcrResult(result.Lines
            .Where(line => line.RecognitionScore >= DropScore)
            .Select(line => new OcrResultRegion(ToRotatedRect(line.Box), line.Text, line.RecognitionScore))
            .ToArray());
    }

    /// <summary>
    /// 释放模型与会话。
    /// </summary>
    public void Dispose() => _ocr.Dispose();

    /// <summary>
    /// 加载主程序内置的 PP-OCRv6 检测、识别模型和字典。
    /// </summary>
    /// <param name="settings">插件设置。</param>
    private static PaddleOcrAll Load(SimdPaddleOcrSettings settings)
    {
        var backend = settings.Device == SimdOcrDevice.Gpu ? OcrBackend.Vulkan : OcrBackend.Cpu;
        var threads = Math.Clamp(settings.CpuThreads, 0, SimdPaddleOcrSettings.MaxCpuThreads);
        var models = HostModels.V6;
        using var detection = File.OpenRead(models.DetectionModel.ModalPath);
        using var recognition = File.OpenRead(models.RecognitionModel.ModalPath);
        // 字典每行一个文字。最后一个文字可能是空的，必须以换行结尾，否则推理库会少读一个类别
        using var dictionary = new MemoryStream(Encoding.UTF8.GetBytes(string.Join('\n', models.RecLabel()) + "\n"));

        return PaddleOcrAll.Load(detection, null, recognition, dictionary, new PaddleOcrOptions
        {
            // 游戏画面中的文字都是正向的，与主程序一样不使用方向分类模型
            UseDirectionClassification = false,
            // 线程数严格限制文字检测；识别阶段由推理库分配，只能通过并行行数间接减少
            DetIntraOpThreads = threads,
            LineWorkerCount = threads,
            PreprocessWorkerCount = threads,
            // 检测参数与主程序 Det 的默认值一致，推理库自己的默认值会多识别出一些小字和噪点
            Detector = new PaddleOcrDetectorOptions
            {
                Backend = backend,
                LimitSideLength = 960,
                BitmapThreshold = 0.3f,
                BoxThreshold = 0.6f,
                UnclipRatio = 1.5f,
                MaxCandidates = 1000,
            },
            Recognizer = new PaddleOcrRecognizerOptions { Backend = backend },
        });
    }

    /// <summary>
    /// 用主程序自带的图片识别一次，让首次业务调用不必等待编译和初始化。
    /// </summary>
    private void Warmup()
    {
        using var image = Cv2.ImDecode(File.ReadAllBytes(HostModels.TestImagePath), ImreadModes.Color);
        OcrResult(image);
    }

    /// <summary>
    /// 单通道、四通道图像转为 BGR。
    /// </summary>
    /// <returns>转换后的图像，由调用方释放；已经是三通道时返回 null。</returns>
    private static Mat? ToBgr(Mat mat) => mat.Channels() switch
    {
        3 => null,
        4 => mat.CvtColor(ColorConversionCodes.BGRA2BGR),
        1 => mat.CvtColor(ColorConversionCodes.GRAY2BGR),
        var channels => throw new ArgumentException($"不支持 {channels} 通道的图像。", nameof(mat)),
    };

    /// <summary>
    /// 三通道图像的像素。图像可以是另一张图的一部分，行距由调用方另外传入；使用期间不能释放图像。
    /// </summary>
    private static unsafe ReadOnlySpan<byte> Pixels(Mat mat)
        => new(mat.DataPointer, checked((int)mat.Step() * (mat.Height - 1) + mat.Width * 3));

    /// <summary>
    /// 检测框的四个顶点转为旋转矩形，与主程序的转换方式相同。
    /// </summary>
    private static RotatedRect ToRotatedRect(PaddleOcrDetectionBox box) => Cv2.MinAreaRect(
    [
        new Point2f(box.X1, box.Y1),
        new Point2f(box.X2, box.Y2),
        new Point2f(box.X3, box.Y3),
        new Point2f(box.X4, box.Y4),
    ]);
}
