"""
[INPUT]: 依赖 outputs/metrics.json、outputs/enhance/test_<tag>、outputs/detect/{main,mixed}_<tag>、可选 outputs/stats/<tag>/ci.json；
         可选 metrics.json 的 enhance/v2real_<tag>（LOL-v2-real，有则多出 fig_lol_v2real_methods，无则跳过）；
         依赖 experiments/common（路径与 load_rgb）、experiments/exdark.load_image、methods/lam.lam_fuse、configs/params.yaml、matplotlib
[OUTPUT]: 命令行脚本：python -m experiments.report_figs [--tag <版本>]（默认取 params.yaml 的 official_tag）
          写 outputs/figures/<tag>/ 下每张图的 PDF（矢量）与 PNG（300 dpi），以及 captions.md
[POS]: experiments 的报告出图入口，只读结果文件，不跑网络。α 图在 CPU 上按 lam_fuse 重算，并与 per_image.csv 的 alpha_mean 对账。
       ci.json 缺失时跳过 fig_map_ci，其余图不画误差线；ci.json 由统计脚本生成，本脚本只读。
       检测图的方法列表取 detect 结果里实际有的方法：win_v1 起含 lam_fixed、lam_pixel，并多出 fig_exdark_ablation
       （两子集上四种变体的 clip_bright、dark_mean、mAP50）；win_v0 只有四种方法，不出该图
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle

from experiments.common import DATA, OUT, ROOT, load_rgb, to_numpy, to_tensor
from experiments.exdark import load_image
from methods.lam import lam_fuse

# ============================================================
# 统一视觉口径：同一方法全报告同一颜色（类别色经 dataviz 校验器检查，
# 相邻色对 CVD ΔE ≥ 11.8；input 取中性深灰，表示“未处理”的基线）
# ============================================================
COLORS = {"input": "#5a5a5a", "gamma": "#00b894", "clahe": "#f2a600", "multinex": "#257de0",
          "lam_fixed": "#ee7fac", "lam_pixel": "#6a4ce2", "lam": "#f47230"}
LABELS = {"input": "输入", "gamma": "Gamma", "clahe": "CLAHE", "multinex": "Multinex",
          "lam_fixed": "LAM-固定α", "lam_pixel": "LAM-逐像素", "lam": "LAM"}
LOL_METHODS = ["input", "gamma", "clahe", "multinex", "lam_fixed", "lam_pixel", "lam"]
ABL_METHODS = ["multinex", "lam_fixed", "lam_pixel", "lam"]
DET_METHODS = ["input", "gamma", "multinex", "lam_fixed", "lam_pixel", "lam"]   # 实际取结果里有的，见 Results.det_methods
CLASS_ZH = {"Bicycle": "自行车", "Boat": "船", "Bottle": "瓶子", "Bus": "公交车", "Car": "汽车", "Cat": "猫",
            "Chair": "椅子", "Cup": "杯子", "Dog": "狗", "Motorbike": "摩托车", "People": "人", "Table": "桌子"}
BOX_COLOR = "#00e5ff"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ALPHA_CMAP = "viridis"
LABEL_BG = dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85)


def setup_style():
    names = {f.name for f in fm.fontManager.ttflist}
    zh = next((n for n in ("Microsoft YaHei", "SimHei") if n in names), None)
    if zh is None:
        raise RuntimeError("matplotlib 找不到 Microsoft YaHei 或 SimHei，中文无法显示")
    plt.rcParams.update({
        "font.sans-serif": [zh, "DejaVu Sans"], "font.family": "sans-serif", "axes.unicode_minus": False,
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 100,
    })
    return zh


def ygrid(ax, axis="y"):
    ax.grid(True, axis=axis)
    ax.set_axisbelow(True)


def save(fig, out, name, made):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    made.append(name)
    print(f"  写出 {name}.pdf / .png")


# ============================================================
# 数据读取：一律从结果文件读，不写常数
# ============================================================
def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


class Results:
    def __init__(self, tag, ci_path):
        self.tag = tag
        self.cfg = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
        self.metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
        self.enh_dir = OUT / "enhance" / f"test_{tag}"
        self.mixed_dir = OUT / "detect" / f"mixed_{tag}"
        self.lol = self.metrics[f"enhance/test_{tag}"]
        self.lol_v2 = self.metrics.get(f"enhance/v2real_{tag}")
        self.main = self.metrics[f"detect/main_{tag}"]
        self.mixed = self.metrics[f"detect/mixed_{tag}"]
        self.det_methods = [m for m in DET_METHODS if m in self.main["methods"] and m in self.mixed["methods"]]
        self.lol_rows = read_csv(self.enh_dir / "per_image.csv")
        self.mixed_rows = read_csv(self.mixed_dir / "per_image.csv")
        self.ci_path = ci_path
        self.ci = json.loads(ci_path.read_text(encoding="utf-8")) if ci_path.is_file() else None

    def lol_val(self, name, method, key):
        return next(fnum(r[key]) for r in self.lol_rows if r["image_id"] == name and r["method"] == method)

    def mixed_val(self, iid, method, key):
        return next(fnum(r[key]) for r in self.mixed_rows if r["image_id"] == iid and r["method"] == method)

    def ci_iv(self, block, method, key):
        """返回 (lo, hi) 或 None。"""
        if self.ci is None:
            return None
        iv = self.ci.get(block, {}).get("methods", {}).get(method, {}).get(key)
        return None if iv is None else (iv["lo"], iv["hi"])


# ============================================================
# 选图规则（写进 captions.md）
# ============================================================
def pick_lol(res):
    lam = [r for r in res.lol_rows if r["method"] == "lam"]
    top_alpha = max(lam, key=lambda r: fnum(r["alpha_lt1"]))["image_id"]
    mx = [(fnum(r["psnr"]), r["image_id"]) for r in res.lol_rows if r["method"] == "multinex"]
    med = float(np.median([p for p, _ in mx]))
    near = sorted((abs(p - med), n) for p, n in mx if n != top_alpha)
    return [top_alpha] + [n for _, n in near[:2]], med


def pick_mixed(res, k=4):
    by = {}
    for r in res.mixed_rows:
        by.setdefault(r["image_id"], {})[r["method"]] = fnum(r["clip_bright"])
    drops = [(v["multinex"] - v["lam"], iid) for iid, v in by.items()
             if not (math.isnan(v["multinex"]) or math.isnan(v["lam"]))]
    drops.sort(reverse=True)
    return [iid for _, iid in drops[:k]], {iid: d for d, iid in drops[:k]}


def alpha_map(img, lam_cfg):
    """与正式实验同一函数、同一参数：lam_fuse 的 α 只依赖原图，这里把原图同时当作增强图传入。"""
    x = to_tensor(img, "cpu")
    _, a, _ = lam_fuse(x, x, mode="smooth", **lam_cfg)
    return to_numpy(a)[..., 0]


def check_alpha(a, expect, what):
    if not math.isnan(expect) and abs(float(a.mean()) - expect) > 2e-3:
        print(f"  [警告] {what} 重算 α 均值 {a.mean():.4f} 与结果文件 {expect:.4f} 不符")


def corner_text(ax, s, loc="br"):
    x, ha = (0.97, "right") if loc[1] == "r" else (0.03, "left")
    y, va = (0.04, "bottom") if loc[0] == "b" else (0.96, "top")
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=5.5, color="white",
            bbox=dict(boxstyle="round,pad=0.18", fc="black", ec="none", alpha=0.55))


# ============================================================
# 图 1：LOL-v1 定性对比
# ============================================================
def fig_lol_qualitative(res, out, made):
    names, med = pick_lol(res)
    cols = ["input", "gamma", "clahe", "multinex", "lam", "gt", "alpha"]
    heads = {**LABELS, "gt": "真值", "alpha": "LAM 权重 α"}
    lam_cfg = res.cfg["lam"]
    h0, w0 = load_rgb(res.enh_dir / "images" / "input" / names[0]).shape[:2]
    cw = 1.0
    fig = plt.figure(figsize=(cw * len(cols) + 0.35, cw * h0 / w0 * len(names) + 0.25))
    gs = fig.add_gridspec(len(names), len(cols) + 1, width_ratios=[1] * len(cols) + [0.06],
                          wspace=0.03, hspace=0.04, left=0.04, right=0.96, top=0.93, bottom=0.01)
    im = None
    for i, n in enumerate(names):
        for j, c in enumerate(cols):
            ax = fig.add_subplot(gs[i, j])
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == "alpha":
                a = alpha_map(load_rgb(DATA / "LOLv1/Test/input" / n), lam_cfg)
                check_alpha(a, res.lol_val(n, "lam", "alpha_mean"), f"LOL {n}")
                im = ax.imshow(a, cmap=ALPHA_CMAP, vmin=0, vmax=1)
                corner_text(ax, f"α<1 占 {res.lol_val(n, 'lam', 'alpha_lt1'):.1%}")
            elif c == "gt":
                ax.imshow(load_rgb(DATA / "LOLv1/Test/target" / n))
            else:
                ax.imshow(load_rgb(res.enh_dir / "images" / c / n))
                corner_text(ax, f"{res.lol_val(n, c, 'psnr'):.2f} dB")
            if i == 0:
                ax.set_title(heads[c], pad=3)
            if j == 0:
                ax.set_ylabel(n, fontsize=7, labelpad=2)
    cax = fig.add_subplot(gs[:, -1])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2)
    save(fig, out, "fig_lol_qualitative", made)
    return {"names": names, "median": med}


# ============================================================
# 图 2：ExDark 混合光照子集，检测框叠加
# ============================================================
def draw_boxes(ax, dets, thr, h):
    """画全部达阈值的框；标签按置信度从高到低放置，与已放标签重叠的省略，避免文字互相遮挡。"""
    keep = sorted((d for d in dets if d[1] >= thr), key=lambda d: -d[1])
    renderer = ax.figure.canvas.get_renderer()
    placed = []
    for cls, conf, x1, y1, x2, y2 in keep:
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=BOX_COLOR, lw=0.7,
                               path_effects=[pe.Stroke(linewidth=1.4, foreground="black"), pe.Normal()]))
        inside = y1 < 0.05 * h  # 框贴近上边缘时把标签放进框内，防止被图边裁掉
        t = ax.text(max(x1, 0), max(y1, 0), f"{CLASS_ZH.get(cls, cls)} {conf:.2f}", fontsize=4.2, color="black",
                    va="top" if inside else "bottom", ha="left",
                    bbox=dict(boxstyle="square,pad=0.08", fc=BOX_COLOR, ec="none"), clip_on=True)
        bb = t.get_window_extent(renderer).expanded(1.05, 1.1)
        if any(bb.overlaps(q) for q in placed):
            t.remove()
        else:
            placed.append(bb)


def fig_exdark_mixed(res, out, made):
    ids, drops = pick_mixed(res)
    det = json.loads((res.mixed_dir / "detections.json").read_text(encoding="utf-8"))["dets"]
    thr = res.cfg["detector"]["pr_conf"]
    max_side = res.mixed["meta"]["max_side"]
    lam_cfg = res.cfg["lam"]
    cols = ["input", "multinex", "lam", "alpha"]
    heads = {**LABELS, "alpha": "LAM 权重 α"}
    shapes = [load_rgb(res.mixed_dir / "images" / "input" / i).shape[:2] for i in ids]
    cw = 1.65
    ratios = [h / w for h, w in shapes]
    fig = plt.figure(figsize=(cw * len(cols) + 0.3, cw * sum(ratios) + 0.25))
    gs = fig.add_gridspec(len(ids), len(cols) + 1, width_ratios=[1] * len(cols) + [0.05],
                          height_ratios=ratios, wspace=0.03, hspace=0.04,
                          left=0.03, right=0.95, top=1 - 0.2 / (cw * sum(ratios) + 0.25), bottom=0.005)
    im = None
    for i, iid in enumerate(ids):
        for j, c in enumerate(cols):
            ax = fig.add_subplot(gs[i, j])
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == "alpha":
                img, _ = load_image(iid, max_side)
                a = alpha_map(img, lam_cfg)
                check_alpha(a, res.mixed_val(iid, "lam", "alpha_mean"), f"ExDark {iid}")
                im = ax.imshow(a, cmap=ALPHA_CMAP, vmin=0, vmax=1)
                corner_text(ax, f"α 均值 {a.mean():.2f}")
            else:
                img = load_rgb(res.mixed_dir / "images" / c / iid)
                assert img.shape[:2] == shapes[i], f"{iid} 各方法输出尺寸不一致"
                ax.imshow(img)
                ax.set_xlim(-0.5, img.shape[1] - 0.5), ax.set_ylim(img.shape[0] - 0.5, -0.5)
                draw_boxes(ax, det[c][iid], thr, img.shape[0])
                corner_text(ax, f"亮区饱和 {res.mixed_val(iid, c, 'clip_bright'):.1%}")
            if i == 0:
                ax.set_title(heads[c], pad=3)
            if j == 0:
                ax.set_ylabel(iid.rsplit(".", 1)[0], fontsize=6.5, labelpad=2)
    cax = fig.add_subplot(gs[:, -1])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2)
    save(fig, out, "fig_exdark_mixed", made)
    return {"names": ids, "drops": drops, "thr": thr}


# ============================================================
# 柱状图公共件
# ============================================================
def bar_with_ci(ax, x, val, color, iv, width, label=None):
    yerr = None
    if iv is not None:
        lo, hi = iv
        if not (lo - 1e-9 <= val <= hi + 1e-9):
            print(f"  [警告] 点估计 {val:.4f} 不在区间 [{lo:.4f}, {hi:.4f}] 内")
        yerr = [[max(val - lo, 0)], [max(hi - val, 0)]]
    ax.bar(x, val, width, color=color, label=label, edgecolor="white", linewidth=0.6, zorder=2)
    if yerr is not None:
        ax.errorbar(x, val, yerr=yerr, fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8, capthick=0.7, zorder=3)
    return val if iv is None else max(val, iv[1])


def legend_top(fig, methods, ncol=None):
    handles = [Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in methods]
    fig.legend(handles, [LABELS[m] for m in methods], loc="upper center", ncol=ncol or len(methods),
               bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=1.2)


# ============================================================
# 图 3：曝光指标（主子集 vs 混合子集）
# ============================================================
def fig_exposure(res, out, made):
    blocks = [("exdark_main", "主子集", res.main), ("exdark_mixed", "混合光照子集", res.mixed)]
    keys = [("clip_bright", "亮区饱和比例（越低越好）", "{:.1%}"), ("dark_mean", "暗区平均亮度（越高越亮）", "{:.3f}")]
    ms = res.det_methods
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5 if len(ms) <= 4 else 2.7))
    w = 0.72 / len(ms) - 0.015
    rot = 0 if len(ms) <= 4 else 90     # 六根柱时数值竖排，避免相互压住
    for ax, (k, title, fmt) in zip(axes, keys):
        top = 0
        for g, (blk, gname, summ) in enumerate(blocks):
            for i, m in enumerate(ms):
                x = g + (i - (len(ms) - 1) / 2) * (w + 0.015)
                v = summ["methods"][m][k]
                t = bar_with_ci(ax, x, v, COLORS[m], res.ci_iv(blk, m, k), w)
                ax.text(x, t, (" " if rot else "") + fmt.format(v), ha="center", va="bottom",
                        fontsize=5.3 if not rot else 5.0, color=INK2, rotation=rot)
                top = max(top, t)
        ax.set_xticks(range(len(blocks)), [b[1] for b in blocks])
        ax.set_ylim(0, top * (1.15 if not rot else 1.3))
        ax.set_title(title)
        if k == "clip_bright":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ygrid(ax)
    legend_top(fig, ms)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.0)
    save(fig, out, "fig_exposure", made)


# ============================================================
# 图 4：LOL-v1 消融
# ============================================================
def fig_ablation(res, out, made):
    vals = {m: res.lol["methods"][m]["psnr"] for m in ABL_METHODS}
    ivs = {m: res.ci_iv("lol", m, "psnr") for m in ABL_METHODS}
    diffs = None
    if res.ci is not None:
        d = res.ci["lol"].get("diff", {})
        diffs = [(m, d[f"{m}-multinex"]["psnr"]) for m in ABL_METHODS[1:] if f"{m}-multinex" in d]
    fig, axes = plt.subplots(1, 2 if diffs else 1, figsize=(6.4 if diffs else 3.4, 2.5),
                             gridspec_kw={"width_ratios": [1.1, 1]} if diffs else None, squeeze=False)
    ax = axes[0, 0]
    lows = [ivs[m][0] if ivs[m] else vals[m] for m in ABL_METHODS]
    highs = [ivs[m][1] if ivs[m] else vals[m] for m in ABL_METHODS]
    span = max(highs) - min(lows)
    ybot = math.floor(min(lows) - max(span * 0.6, 0.3))
    for i, m in enumerate(ABL_METHODS):
        t = bar_with_ci(ax, i, vals[m], COLORS[m], ivs[m], 0.62)
        ax.text(i, t + span * 0.03 + 0.02, f"{vals[m]:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_ylim(ybot, max(highs) + max(span * 0.25, 0.15))
    ax.set_xticks(range(len(ABL_METHODS)), [LABELS[m] for m in ABL_METHODS])
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("LOL-v1 测试集均值" + ("（95% 区间）" if res.ci else ""))
    ygrid(ax)
    if diffs:
        ax2 = axes[0, 1]
        for i, (m, dv) in enumerate(diffs):
            ax2.errorbar(dv["point"], i, xerr=[[dv["point"] - dv["lo"]], [dv["hi"] - dv["point"]]], fmt="o",
                         color=COLORS[m], ms=5, elinewidth=1.2, capsize=2.5, mec="white", mew=0.6)
            ax2.text(dv["hi"], i - 0.16, f"{dv['point']:+.2f} dB，P(>0)={dv['frac_gt0']:.2f}",
                     fontsize=6, va="bottom", ha="right", color=INK2, bbox=LABEL_BG, zorder=4)
        ax2.axvline(0, color=INK2, lw=0.7, ls="--")
        ax2.set_yticks(range(len(diffs)), [LABELS[m] for m, _ in diffs])
        ax2.set_ylim(len(diffs) - 0.5, -0.7)
        ax2.set_xlabel("相对 Multinex 的 PSNR 差值 (dB)")
        ax2.set_title("配对差值与 95% 区间")
        ygrid(ax2, "x")
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_ablation", made)


# ============================================================
# 图 5：LOL-v1 七方法指标与耗时；LOL-v2-real 有结果时同风格再出一张指标图
# ============================================================
def lol_metric_bars(res, entry, block, out, name, made):
    """entry: metrics.json 的一个 enhance 条目；block: ci.json 的节名。"""
    keys = [("psnr", "PSNR (dB) ↑", "{:.2f}"), ("ssim", "SSIM ↑", "{:.3f}"), ("lpips", "LPIPS ↓", "{:.3f}")]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5))
    for ax, (k, title, fmt) in zip(axes, keys):
        top = 0
        for i, m in enumerate(LOL_METHODS):
            v = entry["methods"][m][k]
            t = bar_with_ci(ax, i, v, COLORS[m], res.ci_iv(block, m, k), 0.7)
            ax.text(i, t, " " + fmt.format(v), ha="center", va="bottom", fontsize=4.8, color=INK2, rotation=90)
            top = max(top, t)
        ax.set_ylim(0, top * 1.22)
        ax.set_xticks(range(len(LOL_METHODS)), [LABELS[m] for m in LOL_METHODS], rotation=45, ha="right",
                      rotation_mode="anchor")
        ax.set_title(title)
        ygrid(ax)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, name, made)


def fig_lol_methods(res, out, made):
    lol_metric_bars(res, res.lol, "lol", out, "fig_lol_methods", made)
    if res.lol_v2 is not None:
        lol_metric_bars(res, res.lol_v2, "lol_v2real", out, "fig_lol_v2real_methods", made)

    # 耗时：input 不做处理（0 ms），对数轴无法表示，从图中略去
    ms = [m for m in LOL_METHODS if res.lol["methods"][m]["time_ms"] > 0]
    fig, ax = plt.subplots(figsize=(3.6, 2.2))
    for i, m in enumerate(ms):
        v = res.lol["methods"][m]["time_ms"]
        ax.barh(i, v, 0.62, color=COLORS[m], edgecolor="white", linewidth=0.6, zorder=2)
        ax.text(v * 1.08, i, f"{v:.1f} ms", va="center", fontsize=6.5, color=INK)
    ax.set_xscale("log")
    tmax = max(res.lol["methods"][m]["time_ms"] for m in ms)
    ax.set_xlim(min(res.lol["methods"][m]["time_ms"] for m in ms) / 2, tmax * 6)
    ax.set_yticks(range(len(ms)), [LABELS[m] for m in ms])
    ax.invert_yaxis()
    ax.set_xlabel("单张耗时 (ms，对数轴)")
    dev = res.lol["meta"].get("device", "")
    ax.set_title("LOL-v1 单张耗时（RTX 4060）" if dev == "cuda" else f"LOL-v1 单张耗时（{dev}）")
    ygrid(ax, "x")
    fig.tight_layout()
    save(fig, out, "fig_lol_time", made)


# ============================================================
# 图 7：ExDark 消融（两子集 × 四种变体 × 曝光与检测指标）
#   LOL-v1 上 α 几乎处处为 1，四种变体难分；ExDark 有亮区，空间自适应与光照平滑的作用在这里才显现
# ============================================================
def fig_exdark_ablation(res, out, made):
    if not all(m in res.det_methods for m in ABL_METHODS):
        print("  [跳过] fig_exdark_ablation：检测结果缺少 lam_fixed / lam_pixel（win_v1 起才有）")
        return False
    blocks = [("exdark_main", "主子集", res.main), ("exdark_mixed", "混合光照子集", res.mixed)]
    keys = [("clip_bright", "亮区饱和比例 ↓", "{:.1%}"), ("dark_mean", "暗区平均亮度 ↑", "{:.3f}"),
            ("map50", "mAP50 ↑", "{:.3f}")]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6))
    w = 0.18
    for ax, (k, title, fmt) in zip(axes, keys):
        top = 0
        for g, (blk, gname, summ) in enumerate(blocks):
            for i, m in enumerate(ABL_METHODS):
                x = g + (i - (len(ABL_METHODS) - 1) / 2) * (w + 0.015)
                v = summ["methods"][m][k]
                t = bar_with_ci(ax, x, v, COLORS[m], res.ci_iv(blk, m, k), w)
                ax.text(x, t, " " + fmt.format(v), ha="center", va="bottom", fontsize=5.0, color=INK2, rotation=90)
                top = max(top, t)
        ax.set_xticks(range(len(blocks)), [b[1] for b in blocks])
        ax.set_ylim(0, top * 1.32)
        ax.set_title(title)
        if k == "clip_bright":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ygrid(ax)
    legend_top(fig, ABL_METHODS)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.6)
    save(fig, out, "fig_exdark_ablation", made)
    return True


# ============================================================
# 图 6：ExDark 主子集 mAP50 区间
# ============================================================
def fig_map_ci(res, out, made):
    if res.ci is None:
        print(f"  [跳过] fig_map_ci：{rel(res.ci_path)} 不存在，等统计脚本生成后重跑本脚本")
        return False
    blk = res.ci["exdark_main"]
    ms = [m for m in res.det_methods if m in blk["methods"]]
    diff_keys = [k for k in ("multinex-input", "lam-input", "gamma-input", "lam-multinex", "lam-lam_fixed",
                             "lam-lam_pixel") if k in blk["diff"]]
    rows = max(len(ms), len(diff_keys))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 0.6 + 0.42 * rows), gridspec_kw={"width_ratios": [1, 1.15]})
    for i, m in enumerate(ms):
        iv = blk["methods"][m]["map50"]
        p = res.main["methods"][m]["map50"]
        ax1.errorbar(p, i, xerr=[[p - iv["lo"]], [iv["hi"] - p]], fmt="o", color=COLORS[m], ms=5,
                     elinewidth=1.2, capsize=2.5, mec="white", mew=0.6)
        ax1.text(p, i - 0.2, f"{p:.3f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax1.set_yticks(range(len(ms)), [LABELS[m] for m in ms])
    ax1.set_ylim(len(ms) - 0.5, -0.7)
    ax1.set_xlabel("mAP50")
    ax1.set_title("各方法 mAP50 与 95% 区间")
    ygrid(ax1, "x")
    for i, k in enumerate(diff_keys):
        dv = blk["diff"][k]["map50"]
        a, b = k.split("-")
        ax2.errorbar(dv["point"], i, xerr=[[dv["point"] - dv["lo"]], [dv["hi"] - dv["point"]]], fmt="o",
                     color=COLORS[a], ms=5, elinewidth=1.2, capsize=2.5, mec="white", mew=0.6)
        ax2.text(dv["hi"], i - 0.2, f"{dv['point']:+.3f}，P(>0)={dv['frac_gt0']:.2f}", ha="right",
                 va="bottom", fontsize=5.8, color=INK2, bbox=LABEL_BG, zorder=4)
    ax2.axvline(0, color=INK2, lw=0.7, ls="--")
    ax2.set_yticks(range(len(diff_keys)), [f"{LABELS[k.split('-')[0]]} − {LABELS[k.split('-')[1]]}" for k in diff_keys])
    ax2.set_ylim(len(diff_keys) - 0.5, -0.7)
    ax2.set_xlabel("mAP50 配对差值")
    ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax2.set_title("配对差值与 95% 区间")
    ygrid(ax2, "x")
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "fig_map_ci", made)
    return True


# ============================================================
# 图注文档
# ============================================================
def rel(p):
    """项目内路径写成相对根目录的正斜杠路径，项目外路径原样返回。"""
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def write_captions(res, out, made, info):
    tag = res.tag
    lol_f = f"outputs/enhance/test_{tag}"
    mix_f = f"outputs/detect/mixed_{tag}"
    ci_f = rel(res.ci_path)
    has_ci = res.ci is not None
    ci_note = f"误差线为 {ci_f} 的图像级配对自助法 95% 百分位区间（B={res.ci['meta']['B']}）。" if has_ci else \
        f"本次运行时 {ci_f} 不存在，图中无误差线；该文件生成后重跑脚本即补上。"
    q, m = info["lol"], info["mixed"]
    q0 = q["names"][0]
    lam = res.cfg["lam"]
    lm, mm = res.lol["methods"], res.mixed["methods"]
    n_det_zh = {4: "四", 6: "六"}.get(len(res.det_methods), str(len(res.det_methods)))
    det_names = "、".join(LABELS[x] for x in res.det_methods)
    sec = [f"# 报告插图说明（{tag}）\n",
           f"全部图由 `python -m experiments.report_figs --tag {tag}` 生成，数值全部读自结果文件。"
           f"每张图有 PDF（矢量，供 XeLaTeX 插入）与 PNG（300 dpi）两份。同一方法在所有图中颜色相同。\n"]
    if "fig_lol_qualitative" in made:
        sec.append(f"""## fig_lol_qualitative

- 图意：LOL-v1 测试集 3 张图的增强效果对比。列依次为输入、Gamma、CLAHE、Multinex、LAM、真值和 LAM 权重图 α。图块右下角标注该图该方法的 PSNR；α 列标注 α<1 的像素占比。α 越接近 1，LAM 越多采用 Multinex 输出；α 越接近 0，越多保留原图。
- 数据来源：`{lol_f}/images/<方法>/<图名>`、`data/LOLv1/Test/target`、`{lol_f}/per_image.csv`。α 由原图按 `methods/lam.py` 的 `lam_fuse`（smooth 模式，τl={lam['tau_l']}，τh={lam['tau_h']}，σ={lam['sigma']}）在 CPU 上重算，均值与 per_image.csv 的 alpha_mean 一致。
- 读图要点：{q0} 中 α<1 的区域是原图偏亮的区域，LAM 在那里保留原图，该图 PSNR 由 Multinex 的 {res.lol_val(q0, 'multinex', 'psnr'):.2f} dB 变为 {res.lol_val(q0, 'lam', 'psnr'):.2f} dB；其余两张 α 全为 1，LAM 与 Multinex 输出相同。LOL-v1 是整图均匀暗光数据，真值的亮区同样被提亮，所以 LAM 在这里不带来 PSNR 收益。
- 选图规则：lam 方法 alpha_lt1 最大的 1 张（{q['names'][0]}），加 Multinex PSNR 最接近中位数（{q['median']:.2f} dB）的 2 张（{q['names'][1]}、{q['names'][2]}）。
- 建议图题：LOL-v1 测试集增强结果对比与 LAM 权重图
""")
    if "fig_exdark_mixed" in made:
        dr = "、".join(f"{n}（降 {m['drops'][n] * 100:.1f} 个百分点）" for n in m["names"])
        sec.append(f"""## fig_exdark_mixed

- 图意：ExDark 混合光照子集中 4 张同时含强光源与暗区的图。列依次为输入、Multinex、LAM 和 LAM 权重图 α。前三列叠加置信度 ≥ {m['thr']} 的 YOLO26n 检测框，标签为类别与置信度；图块右下角标注亮区饱和比例 clip_bright。α 在灯光附近接近 0，LAM 在这些位置保留原图，从而抑制 Multinex 的过曝。
- 数据来源：`{mix_f}/images/<方法>/<图名>`、`{mix_f}/detections.json`、`{mix_f}/per_image.csv`。检测框坐标是检测时输入图像的像素坐标，该图像即保存的输出图（长边上限 {res.mixed['meta']['max_side']}，同一缩放），因此直接叠加。α 按 `experiments/exdark.load_image` 的同一缩放读原图后重算。
- 选图规则：per_image.csv 中 clip_bright 从 multinex 到 lam 下降最多的 4 张：{dr}。
- 建议图题：混合光照场景下 Multinex 与 LAM 的增强和检测结果对比
""")
    if "fig_exposure" in made:
        sec.append(f"""## fig_exposure

- 图意：两个 ExDark 子集上{n_det_zh}种方法（{det_names}）的无参考曝光指标。左图为亮区饱和比例 clip_bright（原图逐像素亮度 > τh 的像素中，输出任一通道 ≥ 0.98 的比例），右图为暗区平均亮度 dark_mean（原图逐像素亮度 < τl 的像素在输出中的平均亮度）。亮度为 BT.601 加权、不做平滑，逐图计算后取均值。混合光照子集上 LAM 的 clip_bright 为 {mm['lam']['clip_bright']:.1%}，Multinex 为 {mm['multinex']['clip_bright']:.1%}。{ci_note}
- 数据来源：`outputs/metrics.json` 的 `detect/main_{tag}`、`detect/mixed_{tag}`；误差线来自 `{ci_f}`。
- 建议图题：ExDark 两个子集的亮区饱和比例与暗区平均亮度
""")
    if "fig_ablation" in made:
        sec.append(f"""## fig_ablation

- 图意：LOL-v1 测试集消融。Multinex 为去掉 LAM 的基线，LAM-固定α 去掉空间自适应，LAM-逐像素 去掉高斯平滑，LAM 为完整方法。纵轴不从 0 开始，柱顶标注均值。{"右图给出各变体相对 Multinex 的配对 PSNR 差值，P(>0) 为自助样本中差值大于 0 的比例。" if has_ci else ""}{ci_note}
- 数据来源：`outputs/metrics.json` 的 `enhance/test_{tag}`；误差线与配对差值来自 `{ci_f}`。
- 建议图题：LOL-v1 上 LAM 各组成部分的消融结果
""")
    if "fig_lol_methods" in made:
        sec.append(f"""## fig_lol_methods

- 图意：LOL-v1 测试集七种方法的 PSNR、SSIM、LPIPS 均值。PSNR 与 SSIM 越高越好，LPIPS 越低越好。{ci_note}
- 数据来源：`outputs/metrics.json` 的 `enhance/test_{tag}`；误差线来自 `{ci_f}` 的 `lol`。
- 建议图题：LOL-v1 测试集各方法的有参考指标
""")
    if "fig_lol_v2real_methods" in made:
        v2 = res.lol_v2
        sec.append(f"""## fig_lol_v2real_methods

- 图意：LOL-v2-real 测试集（{v2['methods']['lam']['n']} 对）七种方法的 PSNR、SSIM、LPIPS 均值，与 fig_lol_methods 同风格。Multinex 用官方 {v2['meta']['checkpoint']} 权重；gamma、CLAHE、LAM 参数与 LOL-v1 相同，未在本数据集上调。{ci_note}
- 数据来源：`outputs/metrics.json` 的 `enhance/v2real_{tag}`；误差线来自 `{ci_f}` 的 `lol_v2real`。
- 建议图题：LOL-v2-real 测试集各方法的有参考指标
""")
    if "fig_lol_time" in made:
        sec.append(f"""## fig_lol_time

- 图意：LOL-v1 测试集单张耗时（15 张取中位数，计时含设备同步），设备为 RTX 4060（{res.lol['meta'].get('device')}），横轴为对数轴。LAM 系列耗时包含 Multinex 推理，LAM 本身只增加 {lm['lam']['time_ms'] - lm['multinex']['time_ms']:.2f} ms。输入不做处理，耗时为 0，图中略去。
- 数据来源：`outputs/metrics.json` 的 `enhance/test_{tag}` 各方法 time_ms。
- 建议图题：LOL-v1 各方法单张处理耗时
""")
    if "fig_map_ci" in made:
        sec.append(f"""## fig_map_ci

- 图意：ExDark 主子集{n_det_zh}种方法的 mAP50 点估计与 95% 区间（左），以及关键方法对的配对差值区间（右）。区间跨过 0 的差值在当前样本量下没有确定方向。
- 数据来源：`outputs/metrics.json` 的 `detect/main_{tag}`（点估计）、`{ci_f}` 的 `exdark_main`（区间与 frac_gt0）。
- 建议图题：ExDark 主子集各方法 mAP50 及其 95% 置信区间
""")
    else:
        sec.append(f"## fig_map_ci\n\n- 本次运行时 `{ci_f}` 不存在，未生成。统计脚本生成该文件后重跑本脚本。\n")
    if "fig_exdark_ablation" in made:
        sec.append(exdark_ablation_caption(res, tag, ci_f, ci_note))
    (out / "captions.md").write_text("\n".join(sec), encoding="utf-8")
    print(f"  写出 captions.md")


def exdark_ablation_caption(res, tag, ci_f, ci_note):
    """fig_exdark_ablation 的图注；有 ci.json 时写出 lam-lam_fixed、lam-lam_pixel 的配对差值与区间。"""
    lines = []
    if res.ci is not None:
        for blk, gname in (("exdark_main", "主子集"), ("exdark_mixed", "混合光照子集")):
            d = res.ci[blk]["diff"]
            for key, what in (("lam-lam_fixed", "LAM − LAM-固定α"), ("lam-lam_pixel", "LAM − LAM-逐像素")):
                if key not in d:
                    continue
                cb, mp = d[key]["clip_bright"], d[key]["map50"]
                lines.append(f"{gname} {what}：clip_bright {cb['point'] * 100:+.1f} 个百分点"
                             f"（95% 区间 [{cb['lo'] * 100:+.1f}, {cb['hi'] * 100:+.1f}]），"
                             f"mAP50 {mp['point']:+.3f}（[{mp['lo']:+.3f}, {mp['hi']:+.3f}]）")
    diff_txt = ("- 配对差值：" + "；".join(lines) + "。区间跨过 0 的差值在当前样本量下没有确定方向。\n") if lines else ""
    return f"""## fig_exdark_ablation

- 图意：ExDark 两个子集上 LAM 四种消融变体的亮区饱和比例 clip_bright、暗区平均亮度 dark_mean 与 mAP50。Multinex 为去掉 LAM 的基线，LAM-固定α 全图用一个 α（取正式 α 的均值），去掉空间自适应；LAM-逐像素 用不平滑的逐像素亮度算 α，去掉光照平滑；LAM 为完整方法。LOL-v1 上 α 几乎处处为 1，四种变体难分；ExDark 有亮区，变体差异在这里显现。{ci_note}
- 读图注意：clip_bright 的亮区就是原图逐像素亮度 > τh 的像素，LAM-逐像素 在这些像素上 α=0、输出等于原图，所以它的 clip_bright 恒等于输入；暗区（逐像素亮度 < τl）上它的 α=1，dark_mean 恒等于 Multinex。它在两项曝光指标上的数值由定义决定，不能当作“更好”的证据；比较它与 LAM 时看 mAP50 与定性图。
{diff_txt}- 数据来源：`outputs/metrics.json` 的 `detect/main_{tag}`、`detect/mixed_{tag}`；误差线与配对差值来自 `{ci_f}` 的 `exdark_main`、`exdark_mixed`。
- 建议图题：ExDark 上 LAM 空间自适应与光照平滑的消融结果
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="默认取 params.yaml 的 official_tag")
    ap.add_argument("--ci", default=None, help="置信区间文件，默认 outputs/stats/<tag>/ci.json")
    ap.add_argument("--out", default=None, help="输出目录，默认 outputs/figures/<tag>")
    args = ap.parse_args()
    args.tag = args.tag or yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))["official_tag"]

    font = setup_style()
    ci_path = Path(args.ci) if args.ci else OUT / "stats" / args.tag / "ci.json"
    out = Path(args.out) if args.out else OUT / "figures" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    res = Results(args.tag, ci_path.resolve())
    print(f"字体 {font}；ci.json {'已找到' if res.ci else '不存在'}；输出 {out}")

    made, info = [], {}
    info["lol"] = fig_lol_qualitative(res, out, made)
    info["mixed"] = fig_exdark_mixed(res, out, made)
    fig_exposure(res, out, made)
    fig_ablation(res, out, made)
    fig_lol_methods(res, out, made)
    fig_map_ci(res, out, made)
    fig_exdark_ablation(res, out, made)
    write_captions(res, out, made, info)
    print(f"LOL 选图 {info['lol']['names']}；ExDark 选图 {info['mixed']['names']}")


if __name__ == "__main__":
    main()
