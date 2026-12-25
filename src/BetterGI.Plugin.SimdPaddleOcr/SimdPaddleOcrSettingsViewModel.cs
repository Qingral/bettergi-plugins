using System;
using System.Collections.Generic;
using System.Linq;
using BetterGenshinImpact.Core.Plugins;
using BetterGenshinImpact.Core.Plugins.Pluggables;
using BetterGenshinImpact.Core.Recognition.OCR;
using CommunityToolkit.Mvvm.ComponentModel;

namespace BetterGI.Plugin.SimdPaddleOcr;

/// <summary>
/// 下拉框中的一个选项。
/// </summary>
/// <typeparam name="T">选项值的类型。</typeparam>
/// <param name="Name">显示的文字。</param>
/// <param name="Value">选项值。</param>
public sealed record SettingOption<T>(string Name, T Value);

/// <summary>
/// 插件设置界面的 VM。修改后立即保存，正在使用本插件时下一次识别按新设置重新加载模型。
/// </summary>
[PluginSettingsView(typeof(SimdPaddleOcrSettingsView))]
public sealed partial class SimdPaddleOcrSettingsViewModel : ObservableObject
{
    /// <summary>
    /// 可选的 CPU 线程数，超过处理器核数的不显示。
    /// </summary>
    private static readonly int[] ThreadChoices = [1, 2, 4, 8, SimdPaddleOcrSettings.MaxCpuThreads];

    /// <summary>
    /// 插件上下文，用于读写设置。
    /// </summary>
    private readonly IPluginContext _plugin;

    /// <summary>
    /// 可插拔能力注册表，用于判断当前是否正在使用本插件。
    /// </summary>
    private readonly PluggableRegistry _registry;

    /// <summary>
    /// 推理使用的设备。
    /// </summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsGpu))]
    private SimdOcrDevice _device;

    /// <summary>
    /// CPU 线程数，0 表示自动。
    /// </summary>
    [ObservableProperty]
    private int _cpuThreads;

    /// <summary>
    /// 读取设置。
    /// </summary>
    /// <param name="plugin">插件上下文。</param>
    /// <param name="registry">主程序的可插拔能力注册表。</param>
    public SimdPaddleOcrSettingsViewModel(IPluginContext plugin, PluggableRegistry registry)
    {
        _plugin = plugin;
        _registry = registry;
        // 直接给字段赋值，加载时不触发保存
        var settings = plugin.Settings.Load<SimdPaddleOcrSettings>();
        _device = settings.Device;
        _cpuThreads = settings.CpuThreads;
        // 手动改过设置文件时，把不在列表中的线程数也显示出来
        ThreadOptions = ThreadChoices.Where(count => count <= Environment.ProcessorCount)
            .Append(_cpuThreads)
            .Where(count => count > 0)
            .Distinct()
            .Order()
            .Select(count => new SettingOption<int>(count == SimdPaddleOcrSettings.DefaultCpuThreads ? $"{count} 线程（推荐）" : $"{count} 线程", count))
            .Prepend(new SettingOption<int>("自动", 0))
            .ToList();
    }

    /// <summary>
    /// 可选的运行设备。
    /// </summary>
    public IReadOnlyList<SettingOption<SimdOcrDevice>> DeviceOptions { get; } =
    [
        new("CPU（推荐）", SimdOcrDevice.Cpu),
        new("GPU（Vulkan，实验性）", SimdOcrDevice.Gpu),
    ];

    /// <summary>
    /// 可选的 CPU 线程数。
    /// </summary>
    public IReadOnlyList<SettingOption<int>> ThreadOptions { get; }

    /// <summary>
    /// 是否选择了 GPU，用于显示风险提示。
    /// </summary>
    public bool IsGpu => Device == SimdOcrDevice.Gpu;

    /// <summary>
    /// 设备变化后保存并应用。
    /// </summary>
    partial void OnDeviceChanged(SimdOcrDevice value) => SaveAndApply();

    /// <summary>
    /// 线程数变化后保存并应用。
    /// </summary>
    partial void OnCpuThreadsChanged(int value) => SaveAndApply();

    /// <summary>
    /// 保存设置；当前 OCR 就是本插件时让实例重建，否则等选中本插件时再加载，不影响正在使用的其他模型。
    /// </summary>
    private void SaveAndApply()
    {
        _plugin.Settings.Save(new SimdPaddleOcrSettings { Device = Device, CpuThreads = CpuThreads });
        if (_registry.GetSelection<IOcrService>().Effective.PluginId == _plugin.Manifest.Id)
        {
            _registry.Reset<IOcrService>();
        }
    }
}
