"""
[INPUT]: 依赖 experiments/exdark（数据与子集名单）、experiments/records.RecordWriter、models/multinex、models/detector、
         methods/lam、methods/baselines、experiments/det_metrics、configs/params.yaml
[OUTPUT]: 命令行脚本：python -m experiments.detect_eval --subset main --tag v0
          写 outputs/detect/<subset>_<tag>/per_image.csv、detections.json、summary.json，并合并进 outputs/metrics.json
[POS]: 课程实验二（下游检测）与 ExDark 上的消融。同一检测器、同一输入尺寸、同一类别映射，只换增强方法；
       六路方法：input/gamma/multinex 为对照，lam_fixed/lam_pixel/lam 与 enhance_eval 同一套 lam_fuse 模式，
       用于在有亮区的真实夜景上验证空间自适应与光照平滑。两个子集都另算无参考曝光指标（亮区饱和比例、暗区平均亮度）。
       per_image.csv 走 records.RecordWriter：开题第 15 节字段在前（split=val，scene_id=图名去扩展名，model=检测器权重名，
       degradation="ExDark real"，time_ms=增强+检测），检测扩展列在后。计时前先预热 Multinex 与检测器
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import argparse
import csv
import json
import os

import numpy as np
import yaml

from experiments.common import ROOT, Timer, run_dir, save_rgb, to_numpy, to_tensor, update_metrics
from experiments.det_metrics import evaluate
from experiments.exdark import load_boxes, load_image
from experiments.records import FIELDS as RECORD_FIELDS
from experiments.records import RecordWriter
from methods.baselines import gamma_correct
from methods.lam import lam_fuse, luminance
from models.detector import EXDARK_CLASSES, Detector
from models.multinex import enhance, load_multinex, pick_device

METHODS = ["input", "gamma", "multinex", "lam_fixed", "lam_pixel", "lam"]
LAM_MODES = [("lam_fixed", "fixed"), ("lam_pixel", "pixel"), ("lam", "smooth")]   # 与 enhance_eval 相同
SUBSETS = {"main": "configs/exdark_subset.txt", "mixed": "configs/exdark_mixed.txt"}
EXTRA = ["subset", "n_gt", "n_det_pr", "clip_all", "clip_bright", "dark_mean", "bright_mean", "alpha_mean",
         "time_enh_ms", "time_det_ms"]
FIELDS = RECORD_FIELDS + EXTRA


def exposure_stats(out, inp, tau_l, tau_h):
    """无参考指标：全图与亮区（原图逐像素 BT.601 亮度 > τh，不平滑）的饱和像素比例，暗区（< τl）与亮区的平均亮度。"""
    y_in = to_numpy(luminance(to_tensor(inp, "cpu")))[..., 0]
    y_out = out @ np.array([0.299, 0.587, 0.114], np.float32)
    clipped = (out >= 0.98).any(-1)
    bright, dark = y_in > tau_h, y_in < tau_l
    f = lambda m, v: float(v[m].mean()) if m.any() else float("nan")
    return {"clip_all": float(clipped.mean()), "clip_bright": f(bright, clipped.astype(float)),
            "dark_mean": f(dark, y_out), "bright_mean": f(bright, y_out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="main", choices=list(SUBSETS))
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-side", type=int, default=1280, help="长边上限，增强与检测共用；框同比例缩放")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-images", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
    dev = pick_device(args.device)
    ckpt = cfg["checkpoints"]["real"]
    net = load_multinex(ckpt, dev)
    dcfg = cfg["detector"]
    det = Detector(dcfg["weights"], dcfg["imgsz"], dcfg["conf"], dcfg["iou_nms"],
                   device=dev.type if dev.type != "cuda" else 0)
    lam_cfg = cfg["lam"]
    out = run_dir("detect", f"{args.subset}_{args.tag}", args.overwrite)
    ids = (ROOT / SUBSETS[args.subset]).read_text(encoding="utf-8").split()[: args.limit]

    # 预热：排除首次调用的内核编译与检测器初始化时间（与 enhance_eval 一致，首张图跑 3 次）
    img0, _ = load_image(ids[0], args.max_side)
    x0 = to_tensor(img0, dev)
    for _ in range(3):
        det(to_numpy(enhance(net, x0)))

    gts, dets = {}, {m: {} for m in METHODS}
    with RecordWriter(out / "per_image.csv", FIELDS) as rec:
        for i, iid in enumerate(ids):
            img, s = load_image(iid, args.max_side)
            gts[iid] = [(c, *(v * s for v in box)) for c, *box in load_boxes(iid)]
            x = to_tensor(img, dev)
            imgs, t_enh, alpha_mean = {"input": img}, {"input": 0.0}, {}
            with Timer(dev) as t:
                imgs["gamma"] = gamma_correct(img, cfg["gamma"])
            t_enh["gamma"] = t.ms
            with Timer(dev) as t:
                y = enhance(net, x)
            imgs["multinex"], t_enh["multinex"] = to_numpy(y), t.ms
            for m, mode in LAM_MODES:
                with Timer(dev) as t:
                    fused, alpha, _ = lam_fuse(x, y, mode=mode, **lam_cfg)
                imgs[m], t_enh[m] = to_numpy(fused), t_enh["multinex"] + t.ms
                alpha_mean[m] = float(alpha.mean())

            for m in METHODS:
                with Timer(dev) as t:
                    d = det(imgs[m])
                dets[m][iid] = d
                path = ""
                if args.save_images:
                    path = out / "images" / m / iid
                    save_rgb(path, imgs[m])
                    path = os.path.relpath(path, ROOT)
                rec.write(image_id=iid, scene_id=os.path.splitext(iid)[0], split="val", model=dcfg["weights"],
                          checkpoint=ckpt if m not in ("input", "gamma") else "", method=m,
                          params={"gamma": cfg["gamma"]} if m == "gamma" else (lam_cfg if m.startswith("lam") else {}),
                          degradation="ExDark real", time_ms=t_enh[m] + t.ms, output_path=path,
                          subset=args.subset, n_gt=len(gts[iid]),
                          n_det_pr=sum(1 for z in d if z[1] >= dcfg["pr_conf"]),
                          **exposure_stats(imgs[m], img, lam_cfg["tau_l"], lam_cfg["tau_h"]),
                          alpha_mean=alpha_mean.get(m, ""), time_enh_ms=t_enh[m], time_det_ms=t.ms)
            print(f"[{i + 1}/{len(ids)}] {iid} α={alpha_mean['lam']:.3f}", flush=True)

    summary = {}
    rows = list(csv.DictReader(open(out / "per_image.csv", encoding="utf-8")))
    for m in METHODS:
        r = evaluate(gts, dets[m], EXDARK_CLASSES, 0.5, dcfg["pr_conf"])
        mr = [x for x in rows if x["method"] == m]
        num = lambda k: float(np.nanmean([float(x[k]) for x in mr]))
        r.update({k: num(k) for k in ("clip_all", "clip_bright", "dark_mean", "bright_mean", "time_enh_ms")})
        summary[m] = r
        print(f"{m:9s} mAP50 {r['map50']:.4f}  P {r['precision']:.3f}  R {r['recall']:.3f}  "
              f"clip_bright {r['clip_bright']:.3f}  dark_mean {r['dark_mean']:.3f}")
    meta = {"device": str(dev), "checkpoint": ckpt, "detector": dcfg, "lam": lam_cfg, "gamma": cfg["gamma"],
            "max_side": args.max_side, "n_images": len(ids), "limit": args.limit}
    (out / "detections.json").write_text(json.dumps({"gts": gts, "dets": dets}), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps({"meta": meta, "methods": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.limit:
        update_metrics(f"detect/{args.subset}_{args.tag}", {"meta": meta, "methods": summary})


if __name__ == "__main__":
    main()
