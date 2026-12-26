"""
[INPUT]: 依赖 configs/lol_dev.txt（LOL-v1 训练集固定 20 张）、configs/params.yaml 的 seeds.lol_dev、models/multinex、
         methods/lam、methods/baselines
[OUTPUT]: 对外提供 make_dev；命令行脚本：python -m experiments.tune_dev --tag v0
          写 outputs/tune_dev/<tag>/gamma_grid.csv、lam_grid.csv、best.json；不改 configs/params.yaml，选定值由人回填。
          python -m experiments.tune_dev --check-dev 按种子重建开发集名单并与 configs/lol_dev.txt 逐项比对，不写文件
[POS]: 课程阶段唯一的调参入口。测试集不进入本脚本
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import argparse
import csv
import itertools
import json

import numpy as np
import yaml

from experiments.common import DATA, ROOT, load_rgb, psnr, run_dir, ssim, to_numpy, to_tensor
from methods.baselines import gamma_correct
from methods.lam import lam_fuse
from models.multinex import enhance, load_multinex, pick_device

GAMMAS = [round(g, 2) for g in np.arange(0.20, 0.85, 0.05)]
TAU_L = [0.05, 0.10, 0.15, 0.20, 0.30]
TAU_H = [0.50, 0.65, 0.80]
SIGMAS = [5.0, 15.0, 30.0]


def make_dev(seed, n=20):
    """configs/lol_dev.txt 的生成规则：LOL-v1 训练集文件名按字典序排好，default_rng(seed) 无放回抽 n 张，按编号排序。"""
    names = sorted(p.name for p in (DATA / "LOLv1/Train/input").glob("*.png"))
    pick = np.random.default_rng(seed).choice(names, n, replace=False).tolist()
    return sorted(pick, key=lambda s: int(s.split(".")[0]))


def check_dev():
    seed = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))["seeds"]["lol_dev"]
    fixed = (ROOT / "configs/lol_dev.txt").read_text(encoding="utf-8").split()
    rebuilt = make_dev(seed, len(fixed))
    print(f"seed={seed}，重建 {len(rebuilt)} 张：{' '.join(rebuilt)}")
    raise SystemExit(0 if rebuilt == fixed else "与 configs/lol_dev.txt 不一致")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--device", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--check-dev", action="store_true", help="只核对开发集名单能否按种子重建")
    args = ap.parse_args()
    if args.check_dev:
        check_dev()
    out = run_dir("tune_dev", args.tag, args.overwrite)
    dev = pick_device(args.device)
    net = load_multinex("Multinex_LOL-v1", dev)

    names = (ROOT / "configs/lol_dev.txt").read_text(encoding="utf-8").split()
    pairs = [(load_rgb(DATA / "LOLv1/Train/input" / n), load_rgb(DATA / "LOLv1/Train/target" / n)) for n in names]
    enh = [enhance(net, to_tensor(x, dev)) for x, _ in pairs]

    # ---------- Gamma：开发集平均 PSNR 最大者 ----------
    g_rows = []
    for g in GAMMAS:
        ps = [psnr(gamma_correct(x, g), gt) for x, gt in pairs]
        g_rows.append({"gamma": g, "psnr": float(np.mean(ps))})
    best_g = max(g_rows, key=lambda r: r["psnr"])

    # ---------- LAM：敏感性网格，同时记录 α 的平均值，说明 LOL 上 α 是否接近 1 ----------
    l_rows = []
    base = float(np.mean([psnr(to_numpy(y), gt) for y, (_, gt) in zip(enh, pairs)]))
    for tl, th, s in itertools.product(TAU_L, TAU_H, SIGMAS):
        if th <= tl:
            continue
        ps, ss, am = [], [], []
        for y, (x, gt) in zip(enh, pairs):
            f, a, _ = lam_fuse(to_tensor(x, dev), y, tl, th, s, "smooth")
            f = to_numpy(f)
            ps.append(psnr(f, gt)); ss.append(ssim(f, gt)); am.append(float(a.mean()))
        l_rows.append({"tau_l": tl, "tau_h": th, "sigma": s, "psnr": float(np.mean(ps)),
                       "ssim": float(np.mean(ss)), "alpha_mean": float(np.mean(am)),
                       "delta_psnr_vs_multinex": float(np.mean(ps)) - base})
        print(l_rows[-1], flush=True)

    for fname, rows in [("gamma_grid.csv", g_rows), ("lam_grid.csv", l_rows)]:
        with open(out / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    best = {"gamma": best_g, "multinex_dev_psnr": base,
            "lam_best_psnr": max(l_rows, key=lambda r: r["psnr"]),
            "lam_doc_default": next(r for r in l_rows if (r["tau_l"], r["tau_h"], r["sigma"]) == (0.15, 0.65, 15.0)),
            "note": "Multinex 在 LOL-v1 训练集上训练过，开发集上的 Multinex/LAM 数字偏乐观，只用于看趋势"}
    (out / "best.json").write_text(json.dumps(best, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(best, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
