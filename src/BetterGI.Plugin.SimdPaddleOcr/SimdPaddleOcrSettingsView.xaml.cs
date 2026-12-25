using System.Windows.Controls;

namespace BetterGI.Plugin.SimdPaddleOcr;

/// <summary>
/// 插件的设置界面，DataContext 为 <see cref="SimdPaddleOcrSettingsViewModel"/>，由插件设置弹窗按 VM 类型匹配后创建。
/// </summary>
public partial class SimdPaddleOcrSettingsView : UserControl
{
    /// <summary>
    /// 创建设置界面。
    /// </summary>
    public SimdPaddleOcrSettingsView() => InitializeComponent();
}
