"""
[INPUT]: 依赖 experiments/common（OUT、run_dir）、experiments/det_metrics.evaluate、models/detector.EXDARK_CLASSES；
         只读 outputs/enhance/{test,v2real}_<tag>/per_image.csv、outputs/detect/{main,mixed}_<tag>/{per_image.csv,detections.json}、
         outputs/metrics.json；configs/params.yaml 的 seeds.bootstrap（默认种子）与 detector.pr_conf
[OUTPUT]: 命令行脚本：python -m experiments.stats_ci [--tag <版本>]（默认取 params.yaml 的 official_tag）
          写 outputs/stats/<tag>/ci.json、ci.csv（95% 置信区间，图像级配对自助法，百分位区间）。
          节：lol、exdark_main、exdark_mixed 必有；enhance/v2real_<tag> 存在时多一节 lol_v2real（结构同 lol）。
          ExDark 节的方法与差值按结果目录里实际有的方法取：win_v1 起含 lam_fixed、lam_pixel 及消融差值 lam-lam_fixed、lam-lam_pixel
[POS]: experiments 的统计后处理。不跑模型，只对已有结果重采样；点估计口径与 enhance_eval/detect_eval 的汇总一致，
       写盘前逐项对照 metrics.json，差 ≥ 1e-9 即报错退出
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import argparse
import csv
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import yaml

from experiments.common import OUT, ROOT, run_dir
from experiments.det_metrics import evaluate
from models.detector import EXDARK_CLASSES

LOL_METHODS = ["input", "gamma", "clahe", "multinex", "lam_fixed", "lam_pixel", "lam"]
LOL_METRICS = ["psnr", "ssim", "lpips"]
LOL_DIFFS = [("lam", "multinex"), ("lam_fixed", "multinex"), ("lam_pixel", "multinex"), ("multinex", "input")]
LOL_DIFF_METRICS = ["psnr", "ssim"]

DET_METHODS = ["input", "gamma", "multinex", "lam_fixed", "lam_pixel", "lam"]   # 结果目录缺少的方法跳过
DET_METRICS = ["map50", "precision", "recall", "clip_bright", "dark_mean"]
DET_DIFFS = [("lam", "multinex"), ("multinex", "input"), ("lam", "input"), ("gamma", "input"),
             ("lam", "lam_fixed"), ("lam", "lam_pixel")]   # 后两项是 ExDark 消融：空间自适应、光照平滑
DET_DIFF_METRICS = ["map50", "clip_bright", "dark_mean"]
EVAL_KEYS = ["map50", "precision", "recall"]       # 每次重采样由 evaluate 全体合并重算
IMAGE_KEYS = ["clip_bright", "dark_mean"]          # detect_eval 用逐图 nanmean 汇总

# ci 节名 → metrics.json 键模板；可选节在结果目录缺失时跳过。顺序即 ci.csv 的行序
SECTIONS = {"lol": "enhance/test_{}", "exdark_main": "detect/main_{}", "exdark_mixed": "detect/mixed_{}",
            "lol_v2real": "enhance/v2real_{}"}

LEVEL = 0.95
TOL = 1e-9


# ============================================================
# 区间：百分位法
# ============================================================
def interval(point, boot):
    lo, hi = np.nanpercentile(boot, [100 * (1 - LEVEL) / 2, 100 * (1 + LEVEL) / 2])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def diff_interval(point, boot):
    iv = interval(point, boot)
    iv["frac_gt0"] = float(np.mean(boot > 0))
    return iv


def nanmean_rows(arr, idx):
    """arr: (n,) 逐图值；idx: (B, n) 重采样索引 → (B,) 逐图 nanmean。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(arr[idx], axis=1)


# ============================================================
# LOL（v1 test 与 v2real 同口径）：逐图指标取均值，直接对索引矩阵向量化
# ============================================================
def lol_ci(split, tag, B, seed):
    rows = list(csv.DictReader(open(OUT / f"enhance/{split}_{tag}/per_image.csv", encoding="utf-8")))
    ids = list(dict.fromkeys(r["image_id"] for r in rows))
    table = {(r["method"], r["image_id"]): r for r in rows}
    val = {m: {k: np.array([float(table[m, i][k]) for i in ids]) for k in LOL_METRICS} for m in LOL_METHODS}
    idx = np.random.default_rng(seed).integers(0, len(ids), (B, len(ids)))

    boot = {m: {k: v[idx].mean(axis=1) for k, v in val[m].items()} for m in LOL_METHODS}
    methods = {m: {k: interval(val[m][k].mean(), boot[m][k]) for k in LOL_METRICS} for m in LOL_METHODS}
    diff = {f"{a}-{b}": {k: diff_interval(val[a][k].mean() - val[b][k].mean(), boot[a][k] - boot[b][k])
                         for k in LOL_DIFF_METRICS} for a, b in LOL_DIFFS}
    return {"methods": methods, "diff": diff}, len(ids)


# ============================================================
# ExDark：mAP/P/R 每次重采样都调用 evaluate；重复抽到的图给新键 "id#k"
# ============================================================
_G = {}


def _init_worker(gts, dets, pr_conf, iou):
    _G.update(gts=gts, dets=dets, pr_conf=pr_conf, iou=iou)


def _eval_chunk(idx_chunk, ids, methods):
    """返回 (len(chunk), 方法数, 3) 的 map50/precision/recall。"""
    out = np.empty((len(idx_chunk), len(methods), len(EVAL_KEYS)))
    for b, idx in enumerate(idx_chunk):
        keys = [(f"{ids[j]}#{k}", ids[j]) for k, j in enumerate(idx)]
        gts = {new: _G["gts"][old] for new, old in keys}
        for mi, m in enumerate(methods):
            dets = {new: _G["dets"][m].get(old, []) for new, old in keys}
            r = evaluate(gts, dets, EXDARK_CLASSES, _G["iou"], _G["pr_conf"])
            out[b, mi] = [r[k] for k in EVAL_KEYS]
    return out


def det_ci(subset, tag, B, seed, pr_conf, iou, workers):
    d = OUT / f"detect/{subset}_{tag}"
    raw = json.loads((d / "detections.json").read_text(encoding="utf-8"))
    gts, dets = raw["gts"], raw["dets"]
    ids = list(gts)
    methods = [m for m in DET_METHODS if m in dets]
    diffs = [(a, b) for a, b in DET_DIFFS if a in dets and b in dets]
    rows = list(csv.DictReader(open(d / "per_image.csv", encoding="utf-8")))
    table = {(r["method"], r["image_id"]): r for r in rows}
    img = {m: {k: np.array([float(table[m, i][k]) for i in ids]) for k in IMAGE_KEYS} for m in methods}
    idx = np.random.default_rng(seed).integers(0, len(ids), (B, len(ids)))

    # 点估计：全样本、原始键
    point = {m: {**{k: evaluate(gts, dets[m], EXDARK_CLASSES, iou, pr_conf)[k] for k in EVAL_KEYS},
                 **{k: float(np.nanmean(img[m][k])) for k in IMAGE_KEYS}} for m in methods}

    # 自助样本：按块分给进程池，块顺序固定，结果与进程数无关
    chunks = np.array_split(idx, max(1, workers * 4))
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(gts, dets, pr_conf, iou)) as ex:
        ev = np.concatenate(list(ex.map(_eval_chunk, chunks, [ids] * len(chunks), [methods] * len(chunks))))
    boot = {m: {**{k: ev[:, mi, ki] for ki, k in enumerate(EVAL_KEYS)},
                **{k: nanmean_rows(img[m][k], idx) for k in IMAGE_KEYS}} for mi, m in enumerate(methods)}

    per_method = {m: {k: interval(point[m][k], boot[m][k]) for k in DET_METRICS} for m in methods}
    diff = {f"{a}-{b}": {k: diff_interval(point[a][k] - point[b][k], boot[a][k] - boot[b][k])
                         for k in DET_DIFF_METRICS} for a, b in diffs}
    return {"methods": per_method, "diff": diff}, len(ids)


# ============================================================
# 自检：点估计与 metrics.json 的 *_<tag> 一致
# ============================================================
def check_points(ci, tag):
    ref = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    bad, n = [], 0
    for exp, key in ((e, SECTIONS[e].format(tag)) for e in SECTIONS if e in ci):
        for m, metrics in ci[exp]["methods"].items():
            for k, iv in metrics.items():
                want = ref[key]["methods"][m][k]
                n += 1
                if not abs(iv["point"] - want) < TOL:
                    bad.append(f"{exp}/{m}/{k}: {iv['point']!r} != {want!r}")
    if bad:
        raise SystemExit("点估计与 metrics.json 不一致：\n" + "\n".join(bad))
    return n


def write_csv(path, ci):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "kind", "name", "metric", "point", "lo", "hi", "frac_gt0"])
        for exp in (e for e in SECTIONS if e in ci):
            for kind in ("methods", "diff"):
                for name, metrics in ci[exp][kind].items():
                    for k, iv in metrics.items():
                        w.writerow([exp, "method" if kind == "methods" else "diff", name, k,
                                    iv["point"], iv["lo"], iv["hi"], iv.get("frac_gt0", "")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="默认取 params.yaml 的 official_tag")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=None, help="默认取 params.yaml 的 seeds.bootstrap")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
    args.tag = args.tag or cfg["official_tag"]
    if args.seed is None:
        args.seed = cfg["seeds"]["bootstrap"]
    pr_conf, iou = cfg["detector"]["pr_conf"], 0.5   # 与 detect_eval 调用 evaluate 的口径相同
    out = run_dir("stats", args.tag, args.overwrite)

    t0 = time.perf_counter()
    ci = {"meta": {"tag": args.tag, "B": args.B, "seed": args.seed, "level": LEVEL,
                   "method": "图像级配对自助法，百分位区间",
                   "diff": "diff 节的键 a-b 表示方法 a 的指标减方法 b 的指标，同一组自助样本配对相减；frac_gt0 是差值 > 0 的"
                           "自助样本占比。ExDark 节的 lam-lam_fixed 检验空间自适应（全图一个 α，取正式 α 的均值，对比逐位置 α），"
                           "lam-lam_pixel 检验光照平滑（逐像素亮度对比平滑亮度）；结果目录缺少的方法及其差值不出现"}}
    ci["lol"], n_lol = lol_ci("test", args.tag, args.B, args.seed)
    ci["exdark_main"], n_main = det_ci("main", args.tag, args.B, args.seed, pr_conf, iou, args.workers)
    ci["exdark_mixed"], n_mixed = det_ci("mixed", args.tag, args.B, args.seed, pr_conf, iou, args.workers)
    n_images = {"lol": n_lol, "exdark_main": n_main, "exdark_mixed": n_mixed}
    if (OUT / SECTIONS["lol_v2real"].format(args.tag) / "per_image.csv").exists():
        ci["lol_v2real"], n_images["lol_v2real"] = lol_ci("v2real", args.tag, args.B, args.seed)
    ci["meta"].update({"n_images": n_images, "pr_conf": pr_conf, "iou": iou})
    n_checked = check_points(ci, args.tag)

    (out / "ci.json").write_text(json.dumps(ci, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(out / "ci.csv", ci)
    print(f"自检通过：{n_checked} 个点估计与 metrics.json 一致（差 < {TOL}）")
    print(f"写入 {out}，耗时 {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
