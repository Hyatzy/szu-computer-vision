# Multinex 解析先验说明

> 依据：`third_party/Multinex` commit e15790a，`basicsr/models/archs/Multinex_arch.py` 与 `Options/Multinex_*.yaml`。
> 用途：说明界面增强页展示的 9 张先验图，供报告“方法”一节引用。子模块版本变化后重新核对本文件。

## 1. 网络里实际启用的先验

四个 Multinex 权重（LOL-v1、LOL-v2-real、LOL-v2-synthetic、dagger_NoRef）的先验配置完全相同。`prior_names(net)` 可在运行时核对。

| 栈 | 通道（按顺序） | 公式 | 运算类型 |
|---|---|---|---|
| 亮度 | `rec709` | 0.2126R + 0.7152G + 0.0722B | 线性 |
| 亮度 | `vmax` | max(R,G,B) | 非光滑（max） |
| 亮度 | `lightness` | (max + min)/2 | 非光滑 |
| 亮度 | `l2norm` | √(R²+G²+B²+ε) | 光滑非线性 |
| 颜色 | `Cb`、`Cr` | BT.601 线性组合 | 线性 |
| 颜色 | `r`、`g` | R/(R+G+B)、G/(R+G+B) | 比值，分母趋零时不稳定 |
| 颜色 | `S` | (max − min)/max | 比值，非光滑 |

代码里另有 `mean`、`ycgco`、`U/V`、`O1/O2` 五种先验，yaml 中均关闭。

## 2. 先验在网络里的流向

1. `illum_extractor` 输出 4 通道，`chroma_extractor` 输出 5 通道。
2. 每个栈的输出同时送入两处：1×1 `stem`（线性混合到 C 通道）和 7×7 深度卷积注意力 `*_att`。
3. 注意力经 1×1 投影和 sigmoid 后，逐元素乘在特征上（`per_*_proj: false`，投影共享）。
4. 亮度头输出 1 通道 L̂，颜色头输出 3 通道 Ĉ，`out = Ĉ · L̂ + 输入`。两个头都不加激活。

结论：先验融合发生在 1×1 stem 和注意力掩码里，二者都是学到的固定线性映射加逐像素门控。`PriorProbe` 在提取器出口读取通道，所以界面展示的就是网络实际收到的先验。

[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
