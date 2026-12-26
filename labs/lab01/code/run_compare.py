"""
[INPUT]: 依赖 panorama_stitch（基础示例）的完整流程函数；依赖 wide_panorama 的改进方案、
         diagnose 的视差诊断、parallax_fix 的地面视差修正、seam_blend 的缝合线融合
[OUTPUT]: 命令行入口。对同一组原图依次运行基础示例与改进方案，输出全景图、原图边框叠加图、
          相邻对匹配连线图、重叠区红青对齐预览、错位热图、四种融合对照和 metrics.json
[POS]: code/ 的程序入口，报告里的全部数字都来自它写出的 metrics.json
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
用法：python code/run_compare.py <原图目录或按顺序列出的图片> --out <输出目录>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
# macOS 上 numpy 调用 Accelerate 做矩阵乘法时会误报浮点异常（数值本身有限、正确），屏蔽这类误报
warnings.filterwarnings("ignore", message=".*encountered in matmul")

from panorama_stitch.contracts import StitchOptions                      # noqa: E402
from panorama_stitch.errors import StitchError                            # noqa: E402
from panorama_stitch.features import extract_features, match_pair         # noqa: E402
from panorama_stitch.geometry import compose_transforms, estimate_homography  # noqa: E402
from panorama_stitch.io import SUPPORTED_EXTENSIONS, load_image           # noqa: E402
from panorama_stitch.render import auto_crop, blend_panorama, warp_images  # noqa: E402
from wide_panorama import (                                               # noqa: E402
    border_points, exif_info, fast_crop, match_adjacent, stitch_wide, to_canvas,
)
from diagnose import band_profile, parallax_fit, residual_flow              # noqa: E402
from parallax_fix import correct_ground                                   # noqa: E402
from seam_blend import seam_blend, seam_labels                            # noqa: E402

COLORS = [(230, 60, 60), (60, 170, 60), (50, 110, 230), (230, 160, 30), (170, 60, 200),
          (30, 180, 190), (120, 120, 120), (200, 90, 140), (140, 100, 40), (0, 0, 0)]


def save(path: Path, rgb: np.ndarray, max_side: int | None = None, quality: int = 92) -> None:
    img = Image.fromarray(np.asarray(rgb, np.uint8))
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    img.save(path, quality=quality)


def luminance(img: np.ndarray) -> np.ndarray:
    return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def overlap_diff(layers, gains) -> list[float]:
    """相邻两层在重叠区的平均亮度差（0–255），对不齐时会出现重影，这个值随之变大。"""

    out = []
    for i in range(len(layers) - 1):
        (a, ma), (b, mb) = layers[i], layers[i + 1]
        ov = (ma > 0) & (mb > 0)
        if not ov.any():
            out.append(float("nan"))
            continue
        la = luminance(a[ov].astype(np.float32)) * gains[i]
        lb = luminance(b[ov].astype(np.float32)) * gains[i + 1]
        out.append(float(np.mean(np.abs(la - lb))))
    return out


def draw_outlines(canvas: np.ndarray, polys, crop=None, max_side=2400) -> np.ndarray:
    k = min(1.0, max_side / max(canvas.shape[:2]))
    img = cv2.resize(canvas, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else canvas.copy()
    t = max(2, round(3 * max(img.shape[:2]) / 2400))
    for i, poly in enumerate(polys):
        cv2.polylines(img, [np.round(poly * k).astype(np.int32)], True, COLORS[i % len(COLORS)], t, cv2.LINE_AA)
    if crop is not None:
        cv2.rectangle(img, (round(crop.x * k), round(crop.y * k)),
                      (round(crop.right * k), round(crop.bottom * k)), (255, 255, 255), t)
    return img


def draw_matches(fa, fb, pair, max_lines=160) -> np.ndarray:
    """左右两张分析图并排，绿线为 RANSAC 内点，红线为外点。"""

    A, B = fa.analysis_image, fb.analysis_image
    h = max(A.shape[0], B.shape[0])
    out = np.zeros((h, A.shape[1] + B.shape[1] + 12, 3), np.uint8)
    out[: A.shape[0], : A.shape[1]] = A
    out[: B.shape[0], A.shape[1] + 12:] = B
    off = np.array([A.shape[1] + 12, 0])
    pa = pair.left_pts * fa.analysis_scale
    pb = pair.right_pts * fb.analysis_scale + off
    for keep, color in ((~pair.inliers, (235, 50, 50)), (pair.inliers, (40, 220, 80))):
        idx = np.flatnonzero(keep)
        if len(idx) > max_lines:
            idx = idx[np.linspace(0, len(idx) - 1, max_lines).astype(int)]
        for k in idx:
            p, q = tuple(np.round(pa[k]).astype(int)), tuple(np.round(pb[k]).astype(int))
            cv2.line(out, p, q, color, 1, cv2.LINE_AA)
            cv2.circle(out, p, 3, color, -1, cv2.LINE_AA)
            cv2.circle(out, q, 3, color, -1, cv2.LINE_AA)
    return out


def anaglyph(layer_a, layer_b, pad=40) -> np.ndarray | None:
    """重叠区红青叠加：红通道取前一张，青通道取后一张。对齐处呈灰色，错位处出现彩色双边。"""

    (a, ma), (b, mb) = layer_a, layer_b
    ov = (ma > 0) & (mb > 0)
    if not ov.any():
        return None
    ys, xs = np.nonzero(ov)
    y0, y1 = max(0, ys.min() - pad), min(ov.shape[0], ys.max() + pad)
    x0, x1 = max(0, xs.min() - pad), min(ov.shape[1], xs.max() + pad)
    ga = luminance(a[y0:y1, x0:x1].astype(np.float32))
    gb = luminance(b[y0:y1, x0:x1].astype(np.float32))
    img = np.stack([ga, gb, gb], -1)
    img[~ov[y0:y1, x0:x1]] *= 0.35
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 基础示例（逐步调用，保留中间量）

def run_baseline(images, names, opts):
    """与 panorama_stitch.pipeline.stitch_images 相同的步骤，只是保留未裁剪画布等中间结果。"""

    res = {"ok": False, "pairs": []}
    try:
        feats = [extract_features(im, options=opts) for im in images]
        Hs = []
        for i in range(len(images) - 1):
            m = match_pair(feats[i], feats[i + 1], options=opts, pair_index=i,
                           pair_names=(names[i], names[i + 1]))
            hr = estimate_homography(feats[i], feats[i + 1], m, options=opts)
            Hs.append(hr.transform)
            mm = hr.metrics
            res["pairs"].append({
                "candidate": mm.candidate_count, "ratio": mm.ratio_match_count,
                "mutual": mm.mutual_match_count, "inliers": mm.inlier_count,
                "inlier_ratio": mm.inlier_ratio, "median_err_px": mm.median_reprojection_error_px})
        composed = compose_transforms(Hs, image_count=len(images))
        warped = warp_images(images, composed, options=opts, quality="mobile")
        blended = blend_panorama(warped, options=opts)
        crop = auto_crop(blended.valid_mask, inset=2)
    except StitchError as e:
        res["error_code"], res["error"] = e.code, str(e)
        return res, None
    res["ok"] = True
    return res, dict(warped=warped, blended=blended, crop=crop, composed=composed)


def angular_stretch(map_fn, shape, R, f, c, center_px_per_rad, k=9):
    """沿原图水平中线取 k 个点，求全景里每弧度视角占多少像素（水平、竖直），除以画面中心的值。

    原图上 x 处每弧度像素数：水平 f(1+t^2)，竖直 f*sqrt(1+t^2)，t=(x-cx)/f；
    乘以“全景像素 / 原图像素”的有限差分，就得到全景里该方向每弧度的像素数。
    返回 (水平方向角/度, 水平倍数, 竖直倍数) 列表。理想无拉伸时两个倍数都是 1。
    """

    h, w = shape
    out = []
    for x in np.linspace(0, w - 1, k):
        p = np.array([x, (h - 1) / 2])
        q = map_fn(np.array([p, p + [1, 0], p + [0, 1]], float))
        t = (x - c[0]) / f
        ray = np.array([t, 0.0, 1.0]) @ R
        yaw = math.degrees(math.atan2(ray[0], ray[2]))
        out.append((yaw, float(np.linalg.norm(q[1] - q[0]) * f * (1 + t * t) / center_px_per_rad),
                    float(np.linalg.norm(q[2] - q[0]) * f * math.sqrt(1 + t * t) / center_px_per_rad)))
    return out


def flow_heatmap(mag, mask, vmax=40.0) -> np.ndarray:
    """错位幅值热图：可信像素按 0–vmax 像素着色，不可信处留灰。"""

    v = np.clip(mag / vmax * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(v, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~mask] = (90, 90, 90)
    return rgb


def ground_residuals(layers, gains, offset_v, scale):
    """每对相邻层：按行分带的错位剖面、比例拟合、地平线以下错位中位数。"""

    out = []
    for i in range(len(layers) - 1):
        mag, mask, origin, _ = residual_flow(layers[i], layers[i + 1], (gains[i], gains[i + 1]))
        prof = band_profile(mag, mask, origin, offset_v, scale)
        below = [d for t, d, n in prof if t > 0.01 and n >= 3000]
        above = [d for t, d, n in prof if t < -0.05 and n >= 3000]
        out.append({"profile": prof, "fit": parallax_fit(prof),
                    "ground_median_px": float(np.median(below)) if below else None,
                    "far_median_px": float(np.median(above)) if above else None,
                    "_mag": mag, "_mask": mask, "_origin": origin})
    return out


# ---------------------------------------------------------------- 主程序

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="基础示例与宽视角改进方案对照")
    ap.add_argument("inputs", nargs="+", help="原图目录（按文件名排序即拍摄顺序），或按拍摄顺序列出的图片")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--projections", default="cylindrical,spherical", help="第一个为主投影，做诊断与修正")
    ap.add_argument("--max-side", type=int, default=2048,
                    help="先把原图缩到此长边（默认 2048；0 为不缩，基础示例会因 384 MiB 内存预算把画布缩得很小）")
    a = ap.parse_args(argv)

    if len(a.inputs) == 1 and Path(a.inputs[0]).is_dir():
        paths = sorted(p for p in Path(a.inputs[0]).iterdir() if p.suffix.lower() in SUPPORTED_EXTENSIONS)
    else:
        paths = [Path(p) for p in a.inputs]
    a.out.mkdir(parents=True, exist_ok=True)
    images = [load_image(p) for p in paths]
    if a.max_side:
        images = [cv2.resize(im, None, fx=min(1, a.max_side / max(im.shape[:2])),
                             fy=min(1, a.max_side / max(im.shape[:2])), interpolation=cv2.INTER_AREA)
                  for im in images]
    names = [p.name for p in paths]
    opts = StitchOptions()
    n = len(images)
    anchor = n // 2
    metrics: dict = {"inputs": names, "size": [list(im.shape[:2]) for im in images],
                     "exif": [exif_info(p, im.shape[:2]) for p, im in zip(paths, images)],
                     "max_side": a.max_side}
    print(f"{n} 张：{names}")

    # 改进方案先算一次匹配，供各投影复用
    feats = [extract_features(im, options=opts) for im in images]
    pairs = match_adjacent(feats, opts)
    metrics["pairs_ours"] = [{
        "candidate": p.candidate_count, "ratio": p.ratio_count, "mutual": p.mutual_count,
        "inliers": p.inlier_count, "inlier_ratio": p.inlier_ratio, "median_h_err_px": p.median_h_error,
        "inlier_y_max_frac": float(p.left_pts[p.inliers][:, 1].max() / images[p.index].shape[0]),
        "passes_baseline_gates": bool(p.inlier_count >= opts.min_inliers and p.inlier_ratio >= opts.min_inlier_ratio
                                      and p.median_h_error <= opts.max_median_error_px)} for p in pairs]
    for p in pairs:
        save(a.out / f"pair{p.index + 1}{p.index + 2}_matches.jpg", draw_matches(feats[p.index], feats[p.index + 1], p))

    # ---------------- 改进方案：各投影 + 基础示例的羽化融合
    ours = {}
    for proj in a.projections.split(","):
        r = stitch_wide(images, paths, projection=proj, options=opts, features=feats, pairs=pairs)
        ours[proj] = r
        tag = f"ours_{proj}"
        save(a.out / f"{tag}_crop.jpg", r.image)
        save(a.out / f"{tag}_canvas.jpg", r.full, quality=95)
        polys = [to_canvas(r, i, border_points(*im.shape[:2])) for i, im in enumerate(images)]
        save(a.out / f"{tag}_outline.jpg", draw_outlines(r.full, polys, r.crop))
        for i in range(n - 1):
            g = anaglyph(r.layers[i], r.layers[i + 1])
            if g is not None:
                save(a.out / f"pair{i + 1}{i + 2}_overlap_{proj}.jpg", g, max_side=1600)
        ref = r.scale / r.focal
        st = [angular_stretch(lambda q, i=i: to_canvas(r, i, q), im.shape[:2], r.rotations[i], r.focal,
                              r.centers[i], r.scale) for i, im in enumerate(images)]
        valid_area = float(r.valid.sum())
        crop_ang_w = r.crop.width / r.scale
        if proj == "cylindrical":
            v_top = (r.crop.y + r.offset[1]) / r.scale
            v_bot = (r.crop.bottom + r.offset[1]) / r.scale
            vfov = math.degrees(math.atan(v_bot) - math.atan(v_top))
        elif proj == "spherical":
            vfov = math.degrees(r.crop.height / r.scale)
        else:
            vfov = float("nan")
        m = dict(r.info)
        m.update({
            "scale": r.scale, "offset": list(map(float, r.offset)),
            "rotations": [R.tolist() for R in r.rotations], "centers": [c.tolist() for c in r.centers],
            "canvas_wh": [int(r.full.shape[1]), int(r.full.shape[0])],
            "crop": [r.crop.x, r.crop.y, r.crop.width, r.crop.height],
            "crop_keep_ratio": r.crop.width * r.crop.height / valid_area,
            "crop_hfov_deg": math.degrees(crop_ang_w) if proj != "plane" else float("nan"),
            "crop_vfov_deg": vfov,
            "area_ratio": [float((l[1] > 0).sum()) / (ref ** 2) / (im.shape[0] * im.shape[1])
                           for l, im in zip(r.layers, images)],
            "angular_stretch": st,
            "overlap_absdiff": overlap_diff(r.layers, r.info["exposure_gains"]),
        })
        metrics[tag] = m
        print(f"[{proj}] f0={r.info['focal_init']:.1f}({r.info['focal_source']}) fBA={r.focal:.1f} "
              f"rms {r.info.get('rms_before_px', 0):.2f}->{r.info.get('rms_after_px', 0):.2f}px "
              f"总视角 {r.info['hfov_total_deg']:.1f}° 裁剪 {r.crop.width}x{r.crop.height}")

    # ---------------- 主投影：视差诊断 → 地面视差修正 → 缝合线融合
    proj0 = a.projections.split(",")[0]
    r = ours[proj0]
    gains = r.info["exposure_gains"]
    before = ground_residuals(list(r.layers), gains, r.offset[1], r.scale)
    for i, d in enumerate(before):
        save(a.out / f"pair{i + 1}{i + 2}_flow_before.jpg", flow_heatmap(d["_mag"], d["_mask"]), max_side=1600)
    fixed, fits = correct_ground(images, r, gains)
    after = ground_residuals(fixed, gains, r.offset[1], r.scale)
    for i, d in enumerate(after):
        save(a.out / f"pair{i + 1}{i + 2}_flow_after.jpg", flow_heatmap(d["_mag"], d["_mask"]), max_side=1600)
        g = anaglyph(fixed[i], fixed[i + 1])
        if g is not None:
            save(a.out / f"pair{i + 1}{i + 2}_overlap_{proj0}_fixed.jpg", g, max_side=1600)
    valid_fixed = np.any([l[1] > 0 for l in fixed], axis=0)
    crop2 = fast_crop(r.valid & valid_fixed)
    lab0, _ = seam_labels(list(r.layers), gains)
    lab1, _ = seam_labels(fixed, gains)
    variants = {
        "feather": r.full,
        "seam": seam_blend(list(r.layers), gains, lab0),
        "fixfeather": blend_panorama([l[0] for l in fixed], [l[1] for l in fixed], options=opts).image,
        "fixseam": seam_blend(fixed, gains, lab1),
    }
    sharp = {}
    for k, img in variants.items():
        save(a.out / f"ours_{proj0}_{k}.jpg", crop2.apply(img), quality=95)
        g8 = cv2.cvtColor(np.ascontiguousarray(crop2.apply(img)), cv2.COLOR_RGB2GRAY)
        sharp[k] = float(np.mean(np.abs(cv2.Laplacian(g8, cv2.CV_32F))))   # 清晰度：拉普拉斯绝对值均值
    # 参照：锚图原图（已按同一尺度重采样到画布）在同一裁剪框里的清晰度
    ga = cv2.cvtColor(np.ascontiguousarray(crop2.apply(r.layers[anchor][0])), cv2.COLOR_RGB2GRAY)
    ma = crop2.apply(r.layers[anchor][1]) > 0
    ma = cv2.erode(ma.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    lap = np.abs(cv2.Laplacian(ga, cv2.CV_32F))
    sharp["anchor_only"] = float(lap[ma].mean())
    for k, img in variants.items():
        g8 = cv2.cvtColor(np.ascontiguousarray(crop2.apply(img)), cv2.COLOR_RGB2GRAY)
        sharp[k + "_in_anchor"] = float(np.abs(cv2.Laplacian(g8, cv2.CV_32F))[ma].mean())
    strip = lambda ds: [{k: v for k, v in d.items() if not k.startswith("_")} for d in ds]  # noqa: E731
    metrics["diagnosis"] = {"projection": proj0, "before": strip(before), "after": strip(after),
                            "ground_fix": fits, "crop_compare": [crop2.x, crop2.y, crop2.width, crop2.height],
                            "sharpness": sharp}
    print("地面错位中位数（修正前 → 后）：",
          [f"{b['ground_median_px']:.1f}→{c['ground_median_px']:.1f}" if b["ground_median_px"] else "无"
           for b, c in zip(before, after)])

    # ---------------- 基础示例
    model = ours[proj0]          # 方向角统一用改进方案估出的旋转和焦距来标定
    f_est = model.focal
    base, inter = run_baseline(images, names, opts)
    if inter is not None:
        warped, blended, crop = inter["warped"], inter["blended"], inter["crop"]
        save(a.out / "baseline_crop.jpg", crop.apply(blended.image))
        save(a.out / "baseline_canvas.jpg", blended.image, quality=95)
        polys = [cv2.perspectiveTransform(border_points(*im.shape[:2]).reshape(1, -1, 2), T)[0]
                 for im, T in zip(images, warped.transforms)]
        save(a.out / "baseline_outline.jpg", draw_outlines(blended.image, polys, crop))
        for i in range(n - 1):
            g = anaglyph((warped.images[i], warped.masks[i]), (warped.images[i + 1], warped.masks[i + 1]))
            if g is not None:
                save(a.out / f"pair{i + 1}{i + 2}_overlap_baseline.jpg", g, max_side=1600)
        s = warped.output_scale
        Tinv = np.linalg.inv(warped.transforms[anchor])       # 画布 -> 锚图像平面
        cx = (images[anchor].shape[1] - 1) / 2

        def ang(xc, yc):
            p = Tinv @ np.array([xc, yc, 1.0])
            return math.degrees(math.atan((p[0] / p[2] - cx) / f_est))

        ymid = crop.y + crop.height / 2
        st = [angular_stretch(lambda q, T=T: cv2.perspectiveTransform(q.reshape(1, -1, 2), T)[0], im.shape[:2],
                              model.rotations[i], f_est, model.centers[i], s * f_est)
              for i, (im, T) in enumerate(zip(images, warped.transforms))]
        base.update({
            "canvas_wh": [int(blended.image.shape[1]), int(blended.image.shape[0])],
            "output_scale": s,
            "anchor_transform": warped.transforms[anchor].tolist(),
            "crop": [crop.x, crop.y, crop.width, crop.height],
            "crop_keep_ratio": crop.width * crop.height / float(blended.valid_mask.sum()),
            "crop_hfov_deg": ang(crop.right, ymid) - ang(crop.x, ymid),
            "area_ratio": [float((m > 0).sum()) / s ** 2 / (im.shape[0] * im.shape[1])
                           for m, im in zip(warped.masks, images)],
            "angular_stretch": st,
            "overlap_absdiff": overlap_diff(list(zip(warped.images, warped.masks)), blended.exposure_gains),
            "exposure_gains": list(blended.exposure_gains),
        })
        print(f"[baseline] 画布 {base['canvas_wh']} 缩放 {s:.3f} 裁剪 {crop.width}x{crop.height} "
              f"裁剪视角 {base['crop_hfov_deg']:.1f}°")
    else:
        print(f"[baseline] 失败：{base['error']}")
    metrics["baseline"] = base

    (a.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1, default=float),
                                        encoding="utf-8")
    print(a.out / "metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
