"""
[INPUT]: 依赖 data/ExDark（IAT 整理版：JPEGImages/IMGS、Annotations/LABLE/*.xml、main/val.txt）、OpenCV、numpy
[OUTPUT]: 对外提供 EXD、load_boxes、load_image、make_subsets（命令行：python -m experiments.exdark）
[POS]: ExDark 数据读取与两个固定子集的生成。种子取 configs/params.yaml 的 seeds.exdark；子集名单写进 configs/，之后所有检测实验只读名单
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import json
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml

from experiments.common import DATA, ROOT, load_rgb

EXD = DATA / "ExDark"


def load_boxes(image_id):
    """返回 [(类名, x1, y1, x2, y2)]，原图像素坐标。"""
    root = ET.parse(EXD / "Annotations" / "LABLE" / f"{image_id}.xml").getroot()
    out = []
    for o in root.iter("object"):
        b = o.find("bndbox")
        out.append((o.find("name").text, *(float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return out


def load_image(image_id, max_side=None):
    """返回 (图像, 缩放比例)。max_side 限制长边，框坐标需乘同一比例。"""
    img = load_rgb(EXD / "JPEGImages" / "IMGS" / image_id)
    s = 1.0
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, s


def bright_fraction(img, tau_h=0.65, sigma_frac=0.02):
    """高斯平滑亮度高于 τh 的像素占比，在长边 512 的缩略图上算。"""
    s = 512 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    y = small @ np.array([0.299, 0.587, 0.114], np.float32)
    y = cv2.GaussianBlur(y, (0, 0), sigma_frac * max(y.shape))
    return float((y > tau_h).mean())


# ============================================================
# 子集规则（固定种子，写入 configs/ 后不再变）：
#   exdark_subset.txt  val.txt 随机 150 张，检测主实验
#   exdark_mixed.txt   val.txt 中亮区占比在 [3%, 40%] 的图里随机 30 张，且不与主子集重叠。
#                      用可复现的亮度规则代替人工挑图
# ============================================================
def make_subsets(n_main=150, n_mixed=30, seed=None):
    if seed is None:
        seed = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))["seeds"]["exdark"]
    val = (EXD / "main" / "val.txt").read_text(encoding="utf-8").split()
    rng = np.random.default_rng(seed)
    main = sorted(rng.choice(val, n_main, replace=False).tolist())
    rest = [v for v in val if v not in set(main)]
    frac = {}
    for i, v in enumerate(rest):
        frac[v] = bright_fraction(load_image(v, 1024)[0])
        if i % 200 == 0:
            print(f"亮区扫描 {i}/{len(rest)}", flush=True)
    cand = sorted(v for v, f in frac.items() if 0.03 <= f <= 0.40)
    mixed = sorted(rng.choice(cand, n_mixed, replace=False).tolist())
    (ROOT / "configs/exdark_subset.txt").write_text("\n".join(main) + "\n", encoding="utf-8")
    (ROOT / "configs/exdark_mixed.txt").write_text("\n".join(mixed) + "\n", encoding="utf-8")
    (ROOT / "configs/exdark_mixed_bright_fraction.json").write_text(
        json.dumps({"rule": f"0.03 <= bright_fraction <= 0.40, tau_h=0.65, seed={seed}", "n_candidates": len(cand),
                    "selected": {v: frac[v] for v in mixed}}, indent=2), encoding="utf-8")
    print(f"主子集 {len(main)} 张；混合光照候选 {len(cand)} 张，抽 {len(mixed)} 张")


if __name__ == "__main__":
    make_subsets()
