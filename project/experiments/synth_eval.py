"""
[INPUT]: 依赖 degradation/simulate.simulate_lowlight、models/multinex、methods/lam.lam_fuse、experiments/common、
         experiments/records.RecordWriter、experiments/stats_ci 的 interval/diff_interval、experiments/report_figs 的出图口径、
         configs/params.yaml（lam、checkpoints.lol、seeds.bootstrap）；源图为 LOL-v1 测试集 15 张 target
[OUTPUT]: 命令行脚本：python -m experiments.synth_eval --tag win_v1 [--save-images]
          写 outputs/synth/<tag>/ 的 per_image.csv、summary.json、ci.json，
          以及 fig_synth_examples、fig_synth_metrics 的 PDF+PNG
[POS]: 探索实验（开题第 15 节“退化模拟只作探索工具”）。结果不参与调参，不进正式结论，不写 metrics.json。
       目的：LOL-v1 上 α≈1，看不出 LAM 的空间自适应作用；这里用“低基底 + 高斯亮斑”的合成光照补这个盲区，
       均匀欠曝作对照。参数全部取 params.yaml，不调
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from degradation.simulate import simulate_lowlight
from experiments.common import DATA, ROOT, LpipsMeter, load_rgb, psnr, run_dir, save_rgb, ssim, to_numpy, to_tensor
from experiments.records import FIELDS, RecordWriter
from experiments.report_figs import (ALPHA_CMAP, COLORS, INK, INK2, LABEL_BG, LABELS, bar_with_ci, corner_text,
                                     legend_top, save, setup_style, ygrid)
from experiments.stats_ci import diff_interval, interval
from methods.lam import lam_fuse
from models.multinex import enhance, load_multinex, pick_device

# ============================================================
# 退化设计（固定，写进每行 degradation 列与 summary.json）
#   基底：EV −3（t = 1/8）；亮斑：illum = 1 + (2^(−EV_base) − 1)·exp(−d²/2s²)，中心处 t·illum = 1 即 EV 0
#   亮斑中心：每张图用自己的种子在图像中部 [0.25, 0.75] 内均匀抽取；s = 0.2·min(H, W)
#   噪声：Poisson-Gaussian，a、b 取 simulate_lowlight 默认值；种子 = 图像序号，两种退化共用
#   区域（只按几何定义，两种退化用同一掩码）：亮区 illum ≥ 4（EV ≥ −1），暗区 illum ≤ √2（EV ≤ −2.5）
# ============================================================
BASE_EV = -3.0
PEAK_EV = 0.0
SPOT_SIGMA = 0.2
SPOT_RANGE = (0.25, 0.75)
NOISE = {"a": 0.01, "b": 1e-4}
BRIGHT_ILLUM = 4.0
DARK_ILLUM = 2 ** 0.5
CONDITIONS = {"uniform": "均匀欠曝 EV −3", "spatial": "低基底 + 亮斑"}
SHORT = {"uniform": "均匀", "spatial": "亮斑"}

METHODS = ["input", "multinex", "lam_fixed", "lam_pixel", "lam"]
LAM_VARIANTS = [("lam_fixed", "fixed"), ("lam_pixel", "pixel"), ("lam", "smooth")]
METRICS = ["psnr", "ssim", "lpips", "psnr_bright", "psnr_dark"]
DIFFS = [("lam", "multinex"), ("lam", "lam_fixed"), ("lam", "lam_pixel")]
EXTRA = ["condition", "psnr_bright", "psnr_dark", "alpha_mean", "alpha_bright", "alpha_dark", "alpha_lt1"]
B = 2000


def spot_illum(h, w, seed):
    """返回 (illum HxW, 亮斑几何参数)。中心由图像自己的种子决定，与噪声种子分开取流。"""
    rng = np.random.default_rng([seed, 1])
    cx, cy = (float(rng.uniform(*SPOT_RANGE)) * w, float(rng.uniform(*SPOT_RANGE)) * h)
    s = SPOT_SIGMA * min(h, w)
    yy, xx = np.mgrid[0:h, 0:w]
    peak = 2.0 ** (PEAK_EV - BASE_EV)
    illum = 1.0 + (peak - 1.0) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s ** 2))
    return illum, {"cx": cx, "cy": cy, "sigma_px": s, "base_ev": BASE_EV, "peak_ev": PEAK_EV}


def region_psnr(pred, gt, mask):
    mse = np.mean((pred[mask].astype(np.float64) - gt[mask].astype(np.float64)) ** 2)
    return float(10 * np.log10(1.0 / mse))


def masked_mean(a, mask):
    return float(a[mask].mean())


# ============================================================
# 推理与逐样本记录
# ============================================================
def run(args, cfg, out):
    dev = pick_device(args.device)
    ckpt = cfg["checkpoints"]["lol"]
    net = load_multinex(ckpt, dev)
    lp = LpipsMeter(dev)
    lam_cfg = cfg["lam"]
    names = sorted(p.name for p in (DATA / "LOLv1/Test/target").glob("*.png"))
    names = names[:args.limit] if args.limit else names

    vals = {c: {m: {k: [] for k in METRICS} for m in METHODS} for c in CONDITIONS}
    alpha = {c: {k: [] for k in ("alpha_mean", "alpha_bright", "alpha_dark")} for c in CONDITIONS}
    keep = {}   # spatial 条件下的图像，供示例网格挑选
    with RecordWriter(out / "per_image.csv", FIELDS + EXTRA) as rec:
        for idx, name in enumerate(names):
            ref = load_rgb(DATA / "LOLv1/Test/target" / name)
            h, w = ref.shape[:2]
            illum, spot = spot_illum(h, w, idx)
            bright, dark = illum >= BRIGHT_ILLUM, illum <= DARK_ILLUM
            for cond in CONDITIONS:
                _, noisy, meta = simulate_lowlight(ref, ev=BASE_EV, seed=idx, **NOISE,
                                                   illum_map=illum if cond == "spatial" else None)
                degr = {**meta, "condition": cond, "source": "LOL-v1 test target",
                        "spot": spot if cond == "spatial" else None,
                        "region": {"geometry": spot, "bright": f"illum>={BRIGHT_ILLUM}",
                                   "dark": f"illum<={DARK_ILLUM:.4f}",
                                   "bright_frac": float(bright.mean()), "dark_frac": float(dark.mean())}}
                x = to_tensor(noisy, dev)
                y = enhance(net, x)
                res, amap = {"input": noisy, "multinex": to_numpy(y)}, {}
                for m, mode in LAM_VARIANTS:
                    fused, a, _ = lam_fuse(x, y, mode=mode, **lam_cfg)
                    res[m], amap[m] = to_numpy(fused), to_numpy(a)[..., 0]
                if cond == "spatial":
                    keep[name] = {"ref": ref, "noisy": noisy, "multinex": res["multinex"], "lam": res["lam"],
                                  "alpha": amap["lam"], "bright": bright}
                a_lam = amap["lam"]
                alpha[cond]["alpha_mean"].append(float(a_lam.mean()))
                alpha[cond]["alpha_bright"].append(masked_mean(a_lam, bright))
                alpha[cond]["alpha_dark"].append(masked_mean(a_lam, dark))
                for m in METHODS:
                    r = {"psnr": psnr(res[m], ref), "ssim": ssim(res[m], ref), "lpips": lp(res[m], ref),
                         "psnr_bright": region_psnr(res[m], ref, bright), "psnr_dark": region_psnr(res[m], ref, dark)}
                    for k in METRICS:
                        vals[cond][m][k].append(r[k])
                    path = ""
                    if args.save_images:
                        path = out / "images" / cond / m / name
                        save_rgb(path, res[m])
                    am = amap.get(m)
                    rec.write(image_id=name, scene_id=name.split(".")[0], split="lolv1_test_target",
                              model="" if m == "input" else "Multinex", checkpoint="" if m == "input" else ckpt,
                              method=m, params=lam_cfg if m.startswith("lam") else {}, degradation=degr,
                              psnr=r["psnr"], ssim=r["ssim"], lpips=r["lpips"], time_ms="",
                              output_path=str(path.relative_to(ROOT)) if path else "", condition=cond,
                              psnr_bright=r["psnr_bright"], psnr_dark=r["psnr_dark"],
                              alpha_mean="" if am is None else float(am.mean()),
                              alpha_bright="" if am is None else masked_mean(am, bright),
                              alpha_dark="" if am is None else masked_mean(am, dark),
                              alpha_lt1="" if am is None else float((am < 1).mean()))
                print(name, cond, " ".join(f"{m}={vals[cond][m]['psnr'][-1]:.2f}" for m in METHODS), flush=True)
    meta = {"device": str(dev), "checkpoint": ckpt, "lam": lam_cfg, "n": len(names), "names": names,
            "design": {"base_ev": BASE_EV, "peak_ev": PEAK_EV, "spot_sigma_rel": SPOT_SIGMA,
                       "spot_center_range": SPOT_RANGE, "noise": NOISE, "noise_seed": "图像序号（按文件名排序）",
                       "spot_seed": "[图像序号, 1]", "bright": f"illum>={BRIGHT_ILLUM}（EV>=-1）",
                       "dark": f"illum<={DARK_ILLUM:.4f}（EV<=-2.5）", "masks": "两种退化共用亮斑几何定义的掩码"},
            "note": "探索实验：结果不参与调参，不进正式结论"}
    return meta, vals, alpha, keep


# ============================================================
# 统计：图像级配对自助法（与 stats_ci 同口径：百分位区间，同一索引矩阵配对）
# ============================================================
def bootstrap(vals, alpha, seed):
    ci = {}
    for cond, v in vals.items():
        arr = {m: {k: np.array(x) for k, x in v[m].items()} for m in METHODS}
        n = len(arr["input"]["psnr"])
        idx = np.random.default_rng(seed).integers(0, n, (B, n))
        boot = {m: {k: a[idx].mean(axis=1) for k, a in arr[m].items()} for m in METHODS}
        ci[cond] = {
            "methods": {m: {k: interval(arr[m][k].mean(), boot[m][k]) for k in METRICS} for m in METHODS},
            "diff": {f"{a}-{b}": {k: diff_interval(arr[a][k].mean() - arr[b][k].mean(), boot[a][k] - boot[b][k])
                                  for k in METRICS} for a, b in DIFFS},
            "alpha": {k: float(np.mean(x)) for k, x in alpha[cond].items()},
        }
    return ci


# ============================================================
# 出图（口径沿用 report_figs：同色同名、YaHei、PDF+PNG）
# ============================================================
def pick_examples(vals, names, k=3):
    """按 spatial 条件下 lam−multinex 的全图 PSNR 差值，取最大、中位、最小三张，不挑好看的。"""
    d = np.array(vals["spatial"]["lam"]["psnr"]) - np.array(vals["spatial"]["multinex"]["psnr"])
    order = np.argsort(d)
    picks = [order[-1], order[len(order) // 2], order[0]][:k]
    return [(names[i], float(d[i])) for i in dict.fromkeys(picks)]


def fig_examples(keep, picks, vals, names, out, made):
    cols = [("ref", "参考图（正常光照）"), ("noisy", "退化输入"), ("multinex", "Multinex"), ("lam", "LAM"),
            ("alpha", "LAM 权重 α")]
    h0, w0 = keep[picks[0][0]]["ref"].shape[:2]
    fig = plt.figure(figsize=(1.25 * len(cols) + 0.35, 1.25 * h0 / w0 * len(picks) + 0.3))
    gs = fig.add_gridspec(len(picks), len(cols) + 1, width_ratios=[1] * len(cols) + [0.06],
                          wspace=0.03, hspace=0.04, left=0.06, right=0.95, top=0.92, bottom=0.01)
    im = None
    for i, (n, gain) in enumerate(picks):
        e, j_img = keep[n], names.index(n)
        for j, (c, head) in enumerate(cols):
            ax = fig.add_subplot(gs[i, j])
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if c == "alpha":
                im = ax.imshow(e["alpha"], cmap=ALPHA_CMAP, vmin=0, vmax=1)
                corner_text(ax, f"亮区 α={e['alpha'][e['bright']].mean():.2f}")
            else:
                ax.imshow(np.clip(e[c], 0, 1))
                if c == "ref":
                    ax.contour(e["bright"], levels=[0.5], colors="white", linewidths=0.6, linestyles="--")
                else:
                    v = vals["spatial"]["input" if c == "noisy" else c]
                    corner_text(ax, f"全图 {v['psnr'][j_img]:.2f} / 亮区 {v['psnr_bright'][j_img]:.2f} dB")
            if i == 0:
                ax.set_title(head, pad=3)
            if j == 0:
                ax.set_ylabel(f"{n}\nLAM−Multinex\n全图 {gain:+.2f} dB", fontsize=6, labelpad=2)
    cax = fig.add_subplot(gs[:, -1])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2)
    save(fig, out, "fig_synth_examples", made)


def fig_metrics(ci, out, made):
    keys = [("psnr", "全图 PSNR (dB)"), ("psnr_bright", "亮区 PSNR (dB)"), ("psnr_dark", "暗区 PSNR (dB)")]
    conds = list(CONDITIONS)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), gridspec_kw={"height_ratios": [1, 1.05]})
    w = 0.15
    for ax, (k, title) in zip(axes[0], keys):
        top = 0
        for g, cond in enumerate(conds):
            for i, m in enumerate(METHODS):
                x = g + (i - 2) * (w + 0.01)
                iv = ci[cond]["methods"][m][k]
                t = bar_with_ci(ax, x, iv["point"], COLORS[m], (iv["lo"], iv["hi"]), w)
                ax.text(x, t, " " + f"{iv['point']:.1f}", ha="center", va="bottom", fontsize=4.8, color=INK2,
                        rotation=90)
                top = max(top, t)
        ax.set_xticks(range(len(conds)), [CONDITIONS[c] for c in conds])
        ax.set_ylim(0, top * 1.2)
        ax.set_title(title + "，95% 区间")
        ygrid(ax)
    rows = [(cond, f"{a}-{b}", b) for cond in conds for a, b in DIFFS]
    for ax, (k, title) in zip(axes[1], keys):
        lo = min(ci[c]["diff"][key][k]["lo"] for c, key, _ in rows)
        hi = max(ci[c]["diff"][key][k]["hi"] for c, key, _ in rows)
        ax.set_xlim(min(lo, 0) - 0.05 * (hi - lo), max(hi, 0) + 0.4 * (hi - lo))   # 右侧留出数值标注位
        for i, (cond, key, b) in enumerate(rows):
            dv = ci[cond]["diff"][key][k]
            ax.errorbar(dv["point"], i, xerr=[[dv["point"] - dv["lo"]], [dv["hi"] - dv["point"]]], fmt="o",
                        color=COLORS[b], ms=4, elinewidth=1.1, capsize=2, mec="white", mew=0.5)
            ax.text(0.98, i, f"{dv['point']:+.2f}", transform=ax.get_yaxis_transform(), fontsize=5.5,
                    va="center", ha="right", color=INK2, bbox=LABEL_BG, zorder=4)
        ax.axvline(0, color=INK2, lw=0.7, ls="--")
        ax.axhline(len(DIFFS) - 0.5, color=INK2, lw=0.4)
        ax.set_yticks(range(len(rows)), [f"{SHORT[c]}·LAM−{LABELS[b]}" for c, _, b in rows]
                      if ax is axes[1, 0] else [""] * len(rows))
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlabel(title.replace("PSNR (dB)", "PSNR 差值 (dB)"))
        ygrid(ax, "x")
    axes[1, 1].set_title("LAM 相对各方法的配对差值与 95% 区间", color=INK)
    legend_top(fig, METHODS)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.5, w_pad=1.2)
    save(fig, out, "fig_synth_metrics", made)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 张，冒烟测试用")
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
    out = run_dir("synth", args.tag, args.overwrite)
    meta, vals, alpha, keep = run(args, cfg, out)
    seed = cfg["seeds"]["bootstrap"]
    ci = bootstrap(vals, alpha, seed)
    meta["bootstrap"] = {"B": B, "seed": seed, "level": 0.95, "method": "图像级配对，百分位区间"}
    summary = {c: {m: {k: float(np.mean(vals[c][m][k])) for k in METRICS} for m in METHODS} for c in CONDITIONS}
    (out / "summary.json").write_text(json.dumps({"meta": meta, "conditions": summary,
                                                  "alpha": {c: ci[c]["alpha"] for c in CONDITIONS}},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "ci.json").write_text(json.dumps({"meta": meta["bootstrap"], **ci}, ensure_ascii=False, indent=2),
                                 encoding="utf-8")

    setup_style()
    made = []
    picks = pick_examples(vals, meta["names"])
    fig_examples(keep, picks, vals, meta["names"], out, made)
    fig_metrics(ci, out, made)

    for c in CONDITIONS:
        print(f"== {CONDITIONS[c]}  α 均值 {ci[c]['alpha']}")
        for m in METHODS:
            print(f"  {m:10s} " + "  ".join(f"{k} {summary[c][m][k]:.3f}" for k in METRICS))
        for key, d in ci[c]["diff"].items():
            print(f"  {key:18s} " + "  ".join(f"{k} {d[k]['point']:+.3f} [{d[k]['lo']:+.3f},{d[k]['hi']:+.3f}]"
                                              for k in METRICS))


if __name__ == "__main__":
    main()
