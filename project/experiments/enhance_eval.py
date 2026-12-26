"""
[INPUT]: 依赖 models/multinex、methods/lam、methods/baselines、experiments/common、experiments/records、configs/params.yaml
[OUTPUT]: 命令行脚本：python -m experiments.enhance_eval --split {test,dev,v2real} --tag v0
          写 outputs/enhance/<split>_<tag>/per_image.csv、summary.json，并合并进 outputs/metrics.json
[POS]: 课程实验一（增强对照）与实验三（消融）共用一个入口：一次推理，七种方法同表。
       split 决定数据与 Multinex 权重：test/dev 用 LOL-v1 与 checkpoints.lol；v2real 用 LOL-v2-real 测试集 100 对与
       checkpoints.lol_v2_real。gamma、CLAHE、LAM 参数三个 split 共用 params.yaml，v2real 不另调
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import argparse
import json
import os

import numpy as np
import yaml

from experiments.common import (DATA, ROOT, LpipsMeter, Timer, load_rgb, psnr, run_dir, save_rgb, ssim,
                                to_numpy, to_tensor, update_metrics)
from experiments.records import FIELDS, RecordWriter
from methods.baselines import clahe, gamma_correct
from methods.lam import lam_fuse
from models.multinex import enhance, load_multinex, pick_device

# ============================================================
# 方法表：增强对照 = input/gamma/clahe/multinex/lam；
#        消融     = multinex/lam_fixed/lam_pixel/lam（lam 即平滑亮度融合）
# ============================================================
METHODS = ["input", "gamma", "clahe", "multinex", "lam_fixed", "lam_pixel", "lam"]
EXTRA = ["alpha_mean", "alpha_lt1"]


# split → (params.yaml 的 checkpoints 键, per_image.csv 的 degradation 列)
SPLITS = {"test": ("lol", "LOL-v1 real"), "dev": ("lol", "LOL-v1 real"),
          "v2real": ("lol_v2_real", "LOL-v2 real")}


def lol_pairs(split, limit=None):
    if split == "v2real":
        # 官方 test.py 对 Low/Normal 各自 natsort 后按序配对；两目录文件名相同（00690.png…），按名配对与之等价
        base = DATA / "LOLv2/Real_captured/Test"
        names = sorted(p.name for p in (base / "Low").glob("*.png"))
        names = names[:limit] if limit else names
        return [(n, base / "Low" / n, base / "Normal" / n) for n in names]
    if split == "test":
        names = sorted(p.name for p in (DATA / "LOLv1/Test/input").glob("*.png"))
        base = DATA / "LOLv1/Test"
    else:
        names = (ROOT / "configs/lol_dev.txt").read_text(encoding="utf-8").split()
        base = DATA / "LOLv1/Train"
    names = names[:limit] if limit else names
    return [(n, base / "input" / n, base / "target" / n) for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=list(SPLITS))
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 张，冒烟测试用")
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
    dev = pick_device(args.device)
    ckpt_key, degradation = SPLITS[args.split]
    ckpt = cfg["checkpoints"][ckpt_key]
    net = load_multinex(ckpt, dev)
    lp = LpipsMeter(dev)
    out = run_dir("enhance", f"{args.split}_{args.tag}", args.overwrite)
    lam_cfg = cfg["lam"]

    # 预热：排除首次调用的内核编译时间
    x0 = to_tensor(load_rgb(lol_pairs(args.split, 1)[0][1]), dev)
    for _ in range(3):
        enhance(net, x0)

    rows = {m: [] for m in METHODS}
    with RecordWriter(out / "per_image.csv", FIELDS + EXTRA) as rec:
        for name, fin, fgt in lol_pairs(args.split, args.limit):
            img, gt = load_rgb(fin), load_rgb(fgt)
            x = to_tensor(img, dev)
            results, results_t = {"input": img}, {"input": 0.0}
            for m, fn in [("gamma", lambda: gamma_correct(img, cfg["gamma"])),
                          ("clahe", lambda: clahe(img, **cfg["clahe"]))]:
                with Timer(dev) as t:
                    results[m] = fn()
                results_t[m] = t.ms
            with Timer(dev) as t:
                y = enhance(net, x)
            results["multinex"], results_t["multinex"] = to_numpy(y), t.ms
            alpha_stats = {}
            for m, mode in [("lam_fixed", "fixed"), ("lam_pixel", "pixel"), ("lam", "smooth")]:
                with Timer(dev) as t:
                    fused, alpha, _ = lam_fuse(x, y, mode=mode, **lam_cfg)
                results[m], results_t[m] = to_numpy(fused), results_t["multinex"] + t.ms
                alpha_stats[m] = (float(alpha.mean()), float((alpha < 1).float().mean()))

            for m in METHODS:
                p, s, l = psnr(results[m], gt), ssim(results[m], gt), lp(results[m], gt)
                path = ""
                if args.save_images:
                    path = out / "images" / m / name
                    save_rgb(path, results[m])
                a = alpha_stats.get(m, ("", ""))
                rec.write(image_id=name, scene_id=name.split(".")[0], split=args.split,
                          model="Multinex" if m not in ("input", "gamma", "clahe") else "",
                          checkpoint=ckpt if m not in ("input", "gamma", "clahe") else "",
                          method=m,
                          params={"gamma": cfg["gamma"]} if m == "gamma" else (lam_cfg if m.startswith("lam") else {}),
                          degradation=degradation, psnr=p, ssim=s, lpips=l, time_ms=results_t[m],
                          output_path=os.path.relpath(path, ROOT) if path else "", alpha_mean=a[0], alpha_lt1=a[1])
                rows[m].append((p, s, l, results_t[m]))
            print(name, " ".join(f"{m}={rows[m][-1][0]:.2f}" for m in METHODS), flush=True)

    summary = {}
    for m in METHODS:
        arr = np.array(rows[m])
        summary[m] = {"psnr": arr[:, 0].mean(), "ssim": arr[:, 1].mean(), "lpips": arr[:, 2].mean(),
                      "psnr_std": arr[:, 0].std(), "time_ms": float(np.median(arr[:, 3])), "n": len(arr)}
        summary[m] = {k: float(v) if k != "n" else v for k, v in summary[m].items()}
    meta = {"device": str(dev), "checkpoint": ckpt, "params": cfg, "limit": args.limit}
    (out / "summary.json").write_text(
        json.dumps({"meta": meta, "methods": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.limit:
        update_metrics(f"enhance/{args.split}_{args.tag}", {"meta": meta, "methods": summary})
    for m, v in summary.items():
        print(f"{m:10s} PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.3f}  LPIPS {v['lpips']:.3f}  {v['time_ms']:.1f} ms")


if __name__ == "__main__":
    main()
