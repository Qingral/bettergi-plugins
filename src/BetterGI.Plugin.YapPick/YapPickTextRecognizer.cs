using System;
using System.Buffers;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using BetterGenshinImpact.Core.Plugins;
using BetterGenshinImpact.Core.Recognition.ONNX;
using BetterGenshinImpact.GameTask.AutoPick;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Newtonsoft.Json;
using OpenCvSharp;
using OpenCvSharp.Dnn;

namespace BetterGI.Plugin.YapPick;

/// <summary>
///     来自于 Yap 的拾取文字识别（SVTR 网络），实现标识为 yap_pick.model。
///     https://github.com/Alex-Beng/Yap
/// </summary>
[PluggableImpl("model", "Yap", Description = "专门为拾取和交互文字训练的模型：只能识别部分文字，已知内容识别快且准，占用较高。")]
public sealed class YapPickTextRecognizer : IPickTextRecognizer, IDisposable
{
    /// <summary>
    /// 文字图像拉伸后的宽度。不知道为什么要强制拉伸到 221x32
    /// </summary>
    private const int TextWidth = 221;

    /// <summary>
    /// 模型输入的宽度，文字图像右侧用黑色填充到这个宽度。
    /// </summary>
    private const int InputWidth = 384;

    /// <summary>
    /// 模型输入的高度。
    /// </summary>
    private const int InputHeight = 32;

    /// <summary>
    /// 推理会话，可以多线程同时调用。
    /// </summary>
    private readonly InferenceSession _session;

    /// <summary>
    /// 模型输出的类别序号对应的文字，“|”表示空白。
    /// </summary>
    private readonly Dictionary<int, string> _wordDictionary;

    /// <summary>
    /// 读取插件目录中的字典并加载模型。
    /// </summary>
    /// <param name="sessions">绑定当前推理运行时的会话工厂，由主程序注入。</param>
    /// <param name="plugin">插件上下文，用于定位插件目录中的模型。</param>
    public YapPickTextRecognizer(BgiOnnxSessionFactory sessions, IPluginContext plugin)
    {
        var modelDirectory = Path.Combine(plugin.PluginDirectory, "Models", "Yap");
        var wordJsonPath = Path.Combine(modelDirectory, "index_2_word.json");
        if (!File.Exists(wordJsonPath)) throw new FileNotFoundException("Yap字典文件不存在", wordJsonPath);

        _wordDictionary = JsonConvert.DeserializeObject<Dictionary<int, string>>(File.ReadAllText(wordJsonPath)) ??
                          throw new InvalidDataException("index_2_word.json deserialize failed");

        // 最后加载模型，前面失败时没有需要释放的资源。
        // BgiOnnxModel 的路径参数可以是绝对路径，Global.Absolute 拼接绝对路径时直接返回它
        _session = sessions.CreateInferenceSession(
            new BgiOnnxModel("YapModelTraining", Path.Combine(modelDirectory, "model_training.onnx")), true);
    }

    /// <inheritdoc />
    public string Recognize(Mat textMat)
    {
        var startTime = Stopwatch.GetTimestamp();
        // 将输入数据调整为 (1, 1, 32, 384) 形状的张量
        var input = ToTensor(textMat, out var owner);

        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results;
        using (owner)
        {
            // 创建输入 NamedOnnxValue, 运行模型推理
            results = _session.Run([NamedOnnxValue.CreateFromTensor("input", input)]);
        }

        using (results)
        {
            var result = Decode(results[0].AsTensor<float>());
            Debug.WriteLine($"Yap模型识别 耗时{Stopwatch.GetElapsedTime(startTime).TotalMilliseconds}ms 结果: {result}");
            return result;
        }
    }

    /// <summary>
    /// 释放推理会话。
    /// </summary>
    public void Dispose() => _session.Dispose();

    /// <summary>
    /// 把模型输出解码为文字：每一步取得分最高的类别，合并连续相同的结果并去掉空白。
    /// </summary>
    /// <param name="boxes">模型输出，形状为（步数, 1, 类别数）。</param>
    private string Decode(Tensor<float> boxes)
    {
        var ans = new StringBuilder();
        var lastWord = default(string);
        for (var i = 0; i < boxes.Dimensions[0]; i++)
        {
            var maxIndex = 0;
            var maxValue = -1.0;
            for (var j = 0; j < _wordDictionary.Count; j++)
            {
                var value = boxes[[i, 0, j]];
                if (value > maxValue)
                {
                    maxValue = value;
                    maxIndex = j;
                }
            }

            var word = _wordDictionary[maxIndex];
            if (word != lastWord && word != "|")
            {
                ans.Append(word);
            }

            lastWord = word;
        }

        return ans.ToString();
    }

    /// <summary>
    ///     把文字图像转为模型输入。
    ///     预处理速度比unsafe快5倍以上,且吃的资源还少
    /// </summary>
    /// <param name="textMat">BGR 文字图像。</param>
    /// <param name="tensorMemoryOwner">tensor的Memory，用完需要释放</param>
    private static Tensor<float> ToTensor(Mat textMat, out IMemoryOwner<float> tensorMemoryOwner)
    {
        // 1. 先转灰度再缩放，与主程序内置 Yap 时使用截图灰度图的顺序一致。
        //    Yap 已经改用灰度图了，不做二值化 https://github.com/Alex-Beng/Yap/commit/c2ad1e7b1442aaf2d80782a032e00876cd1c6c84
        using var grey = new Mat();
        Cv2.CvtColor(textMat, grey, ColorConversionCodes.BGR2GRAY);
        using var resized = new Mat();
        Cv2.Resize(grey, resized, new Size(TextWidth, InputHeight));

        // 2. 填充到 384x32
        using var padded = new Mat(new Size(InputWidth, InputHeight), MatType.CV_8UC1, Scalar.Black);
        padded[new Rect(0, 0, TextWidth, InputHeight)] = resized;

        // 3. 使用向量运算代替循环
        using var blob = CvDnn.BlobFromImage(padded, 1.0 / 255.0, default, default, false, false);
        const int length = InputWidth * InputHeight;
        tensorMemoryOwner = MemoryPool<float>.Shared.Rent(length);
        // 内存复制，如果直接传指针构建的话速度还不如多复制一份
        blob.AsSpan<float>().CopyTo(tensorMemoryOwner.Memory.Span);
        return new DenseTensor<float>(tensorMemoryOwner.Memory[..length], [1, 1, InputHeight, InputWidth]);
    }
}
