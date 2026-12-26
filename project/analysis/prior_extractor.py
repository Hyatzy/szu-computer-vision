"""
[INPUT]: 依赖 torch、numpy、matplotlib（viridis 色表）；作用于 models/multinex.load_multinex 返回的网络
         （含 illum_extractor、chroma_extractor 两个子模块）；落盘依赖 experiments/common 的 save_rgb；
         命令行另依赖 models/multinex（load_multinex、enhance）与 experiments/common（load_rgb、to_tensor）
[OUTPUT]: 对外提供 prior_names、PriorProbe、BRANCH、stretch、export_priors；命令行：
          python -m analysis.prior_extractor --image <图> --checkpoint <名> --out outputs/priors/<tag>/<图名>/
          每个先验写 <栈>_<先验>.png（可视化）与 <栈>_<先验>.npz（原始浮点张量），另写 meta.json
[POS]: 开题第 15 节“先验导出”接口（三个科研接口之一）。app.py 用 PriorProbe 在增强页展示 Multinex 的 9 个解析先验；
       export_priors 把同一次前向的先验连同名称、分支、形状、取值范围、归一化方式与替换记录落盘。
       PNG 拉伸与增强页相同（1%–99% 分位 + viridis）。只读写先验通道，不改权重
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

# ============================================================
# 先验通道顺序取自官方提取器的 order 属性（由 yaml 的 flags 决定）
# 亮度栈：IlluminationExtractor.order，例如 rec709 / vmax / lightness / l2norm
# 颜色栈：ChrominanceExtractor.order，例如 Cb / Cr / r / g / S
# 两个栈的输出同时送入 stem 和注意力分支，所以在提取器出口替换即可覆盖全部用途
# ============================================================


def prior_names(net):
    return {"illum": list(net.illum_extractor.order), "chroma": list(net.chroma_extractor.order)}


class PriorProbe:
    """
    with PriorProbe(net) as probe:
        probe.override("illum", "vmax", tensor_or_fn)   # 可选：替换某个先验通道
        y = net(x)
    probe.priors["illum"]["vmax"]  -> (B,1,H,W)，记录的是替换后的值
    override 的值：(B,1,H,W) 张量，或函数 f(原通道) -> 新通道。
    """

    def __init__(self, net):
        self.net = net
        self.names = prior_names(net)
        self.priors = {"illum": {}, "chroma": {}}
        self.overrides = {"illum": {}, "chroma": {}}
        self._handles = []

    def override(self, stack, name, value):
        if name not in self.names[stack]:
            raise KeyError(f"{stack} 栈里没有 {name}，可选 {self.names[stack]}")
        self.overrides[stack][name] = value

    def clear_overrides(self):
        self.overrides = {"illum": {}, "chroma": {}}

    def _hook(self, stack):
        def fn(module, inputs, out):
            chans = list(out.unbind(1))
            for i, name in enumerate(self.names[stack]):
                v = self.overrides[stack].get(name)
                if v is not None:
                    v = v(chans[i].unsqueeze(1)) if callable(v) else v
                    chans[i] = v.to(out).reshape(chans[i].unsqueeze(1).shape).squeeze(1)
            new = torch.stack(chans, 1)
            self.priors[stack] = {n: new[:, i:i + 1].detach() for i, n in enumerate(self.names[stack])}
            return new
        return fn

    def __enter__(self):
        self._handles = [
            self.net.illum_extractor.register_forward_hook(self._hook("illum")),
            self.net.chroma_extractor.register_forward_hook(self._hook("chroma")),
        ]
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []


# ============================================================
# 落盘：一个先验 = 一张 PNG + 一个 npz，文件名 <栈>_<先验>
#   npz 键 prior，存钩子记录的原始张量 (B,1,H,W) float32，不做任何拉伸
#   PNG 只作可视化：取 batch 第 0 张，1%–99% 分位线性拉伸后过 viridis，与 app.py 增强页同一画法
#   meta.json 记录先验名称、所属分支、形状、dtype、min/max/mean、输入归一化、checkpoint、输入图
# ============================================================
BRANCH = {"illum": "亮度", "chroma": "颜色"}
INPUT_NORM = "RGB [0,1]：float32，像素值 /255；enhance() 按官方 test.py 把奇数边反射补成偶数，先验在补边后的图上计算"
PNG_NORM = "batch 第 0 张单通道，1%–99% 分位线性拉伸到 [0,1] 后过 viridis 存 8 位 PNG，仅作可视化，与界面增强页同一画法；原值见同名 npz"


def stretch(m):
    """1%–99% 分位线性拉伸到 [0,1]，与 app.py page_enhance 的先验图同一口径。"""
    lo, hi = np.percentile(m, [1, 99])
    return np.clip((m - lo) / max(hi - lo, 1e-6), 0, 1)


def export_priors(probe, out_dir, image, checkpoint, extra=None, overwrite=False):
    """把 probe.priors（最近一次前向）写到 out_dir，返回写入 meta.json 的字典。
    out_dir 已有内容时抛 FileExistsError，规则同 experiments/common.run_dir。"""
    from matplotlib import colormaps
    from experiments.common import save_rgb   # 延迟导入：app 只用 PriorProbe 时不拉起 experiments

    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} 已有结果。换目录，或加 --overwrite 明确覆盖。")
    if not all(probe.priors.values()):
        raise RuntimeError("probe 里没有先验：先在 with PriorProbe(net) 里跑一次前向")
    out_dir.mkdir(parents=True, exist_ok=True)
    viridis = colormaps["viridis"]
    records = []
    for stack in ("illum", "chroma"):
        for i, name in enumerate(probe.names[stack]):
            t = probe.priors[stack][name].float().cpu().numpy()
            key = f"{stack}_{name}"
            np.savez_compressed(out_dir / f"{key}.npz", prior=t)
            save_rgb(out_dir / f"{key}.png", viridis(stretch(t[0, 0]))[..., :3])
            records.append({"name": name, "branch": BRANCH[stack], "stack": stack, "index": i,
                            "shape": list(t.shape), "dtype": str(t.dtype), "min": float(t.min()),
                            "max": float(t.max()), "mean": float(t.mean()),
                            "png": f"{key}.png", "npz": f"{key}.npz"})
    meta = {"image": str(image), "checkpoint": checkpoint, "input_norm": INPUT_NORM, "png_norm": PNG_NORM,
            **(extra or {}), "formulas": "analysis/PRIORS.md",
            "overrides": {k: sorted(v) for k, v in probe.overrides.items()}, "priors": records}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


# ============================================================
# 命令行：单图一次前向；长边上限默认 1280，与界面增强页和检测实验一致
# ============================================================
def main():
    from experiments.common import ROOT, load_rgb, to_tensor
    from models.multinex import CHECKPOINTS, enhance, load_multinex, pick_device

    ap = argparse.ArgumentParser(description="导出 Multinex 一次前向的 9 个解析先验")
    ap.add_argument("--image", required=True)
    ap.add_argument("--checkpoint", required=True, choices=list(CHECKPOINTS))
    ap.add_argument("--out", required=True, help="例：outputs/priors/<tag>/<图名>/")
    ap.add_argument("--max-side", type=int, default=1280, help="长边上限，与界面增强页一致")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.overwrite:   # 先查目录，再加载网络
        raise SystemExit(f"{out} 已有结果。换目录，或加 --overwrite 明确覆盖。")
    img = load_rgb(args.image)
    h0, w0 = img.shape[:2]
    if max(h0, w0) > args.max_side:
        s = args.max_side / max(h0, w0)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    dev = pick_device(args.device)
    net = load_multinex(args.checkpoint, dev)
    with torch.no_grad(), PriorProbe(net) as probe:
        enhance(net, to_tensor(img, dev))
    src = Path(args.image).resolve()
    image = src.relative_to(ROOT).as_posix() if src.is_relative_to(ROOT) else src.as_posix()
    extra = {"original_size": [h0, w0], "input_size": list(img.shape[:2]), "max_side": args.max_side,
             "device": str(dev)}
    meta = export_priors(probe, out, image, args.checkpoint, extra, args.overwrite)
    print(out.as_posix())
    for r in meta["priors"]:
        print(f"  {r['branch']} {r['name']:<10} {tuple(r['shape'])} {r['dtype']}  "
              f"min {r['min']:.4f} max {r['max']:.4f} mean {r['mean']:.4f}")


if __name__ == "__main__":
    main()
