"""完整流程：手算检查 -> 三视角渲染 -> 单因素对照 -> 诊断。

用法：python3 work/run_all.py   （只需 numpy + Pillow，见 work/README.md）
输出：outputs/renders、outputs/compare、outputs/diag、outputs/run_stats.json
"""
from __future__ import annotations

import json
import os
import sys

import random
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gsplat import checks
from gsplat.diag import trace
from gsplat.colmap_io import (load_scene, observations, project_full, reprojection_errors,
                              track_lengths, undistort_image)
from gsplat.imaging import (box_mean, draw_label, load_rgb, resize_nearest,
                            save_rgb)
from gsplat.render import project_gaussians, render_view, shadow_image, splat

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "work", "poster_data")
OUT_R = os.path.join(ROOT, "outputs", "renders")
OUT_C = os.path.join(ROOT, "outputs", "compare")
OUT_D = os.path.join(ROOT, "outputs", "diag")
for d in (OUT_R, OUT_C, OUT_D):
    os.makedirs(d, exist_ok=True)

SEED = 0
N_POINTS = 3000
OPACITY = 0.85
TARGETS = ["frame_00001.png", "frame_00060.png", "frame_00076.png"]


def hstack(imgs, pad=4):
    h = max(i.shape[0] for i in imgs)
    outs = []
    for i in imgs:
        if i.shape[0] < h:
            i = np.pad(i, ((0, h - i.shape[0]), (0, 0), (0, 0)), mode="edge")
        outs.append(i)
        outs.append(np.zeros((h, pad, 3), dtype=np.float32))
    return np.concatenate(outs[:-1], axis=1)


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse <= 1e-12 else 10 * np.log10(1.0 / mse)


def near_black(img, thr=0.05):
    """近黑像素占比：三通道都 < thr。原图没有这种像素，渲染里它们就是"空洞"。"""
    return round(float((img.max(2) < thr).mean()), 4)


def ls_gain_psnr(x, y):
    """最小二乘最优整体增益 g = <x,y>/<x,x> 缩放渲染后的 PSNR；g=1 也在可选范围内，所以不会低于原 PSNR。"""
    g = float((x * y).sum() / max(float((x * x).sum()), 1e-12))
    return round(psnr(np.clip(g * x, 0, 1), y), 3), round(g, 3)


def nn_dist(x, chunk=500):
    """每个点到其余点的最近邻距离（分块计算，避免 N×N×3 大数组）。"""
    out = np.empty(len(x))
    for s in range(0, len(x), chunk):
        d2 = ((x[s:s + chunk, None, :] - x[None, :, :]) ** 2).sum(-1)
        d2[np.arange(d2.shape[0]), np.arange(s, s + d2.shape[0])] = np.inf
        out[s:s + chunk] = np.sqrt(d2.min(1))
    return out


def occlusion_change(model, pts, cols_all, track, mu, cov, col, opacity, views, dist, names,
                     min_track=5, rad=60.0, ratio=0.75, margin=40, cluster=120.0):
    """步骤 a：用 COLMAP 的真实特征匹配找"换机位后被挡住"的局部（不依赖未优化的高斯渲染）。

    候选：A 图里被 COLMAP 匹配到、轨迹 >= min_track、不在 B 图匹配里、投到 B 图内部的三维点。
    被挡：B 图里该点投影 rad 像素（全分辨率）内有实际匹配到的点，且其深度 < ratio × 候选深度。
    在所有有序视角对里取 A 图中 cluster 像素内最密的一簇；再用高斯渲染的前景深度做旁证。
    """
    from PIL import Image, ImageDraw
    K = model["K_full"]
    imgs = {im["name"]: im for im in model["images"].values()}
    W0, H0 = model["cameras"][1]["width"], model["cameras"][1]["height"]
    per_pair, best = {}, None
    for A in names:
        for B in names:
            if A == B:
                continue
            ia, _ = observations(model, imgs[A])
            ib, xyb = observations(model, imgs[B])
            ia = np.setdiff1d(ia[track[ia] >= min_track], ib)
            uvb, zb = project_full(imgs[B], pts[ia], K, dist)
            ok = (zb > 0.2) & (uvb[:, 0] > margin) & (uvb[:, 0] < W0 - margin) \
                & (uvb[:, 1] > margin) & (uvb[:, 1] < H0 - margin)
            rel = track[ib] >= min_track
            occ_i, occ_xy = ib[rel], xyb[rel]
            _, occ_z = project_full(imgs[B], pts[occ_i], K, dist)
            hits, blockers = [], []
            for k in np.nonzero(ok)[0]:
                m = (np.hypot(*(occ_xy - uvb[k]).T) < rad) & (occ_z < ratio * zb[k])
                if m.any():
                    hits.append(ia[k]); blockers.append(occ_i[m])
            per_pair[f"{A[6:11]}->{B[6:11]}"] = {"candidates": int(ok.sum()), "occluded": len(hits)}
            if not hits:
                continue
            hits = np.array(hits)
            uva, _ = project_full(imgs[A], pts[hits], K, dist)
            near = ((uva[:, None] - uva[None]) ** 2).sum(-1) < cluster ** 2
            g = near[int(np.argmax(near.sum(1)))]
            if best is None or g.sum() > best[2].sum():
                best = (A, B, g, hits, blockers)
    A, B, g, hits, blockers = best
    grp = hits[g]
    blk = np.unique(np.concatenate([b for b, gg in zip(blockers, g) if gg]))
    scale = views[A].W / float(W0)

    # 高斯渲染旁证：前景深度（第一个 α>0.3 的高斯的深度）/ 点自身深度
    def zf_ratio(n, X):
        p = project_gaussians(X, np.tile(np.eye(3) * 1e-8, (len(X), 1, 1)), views[n])
        tr = trace(project_gaussians(mu, cov, views[n]), opacity, views[n].H, views[n].W)
        zf = tr["zfront"][p["v"].astype(int).clip(0, views[n].H - 1), p["u"].astype(int).clip(0, views[n].W - 1)]
        return p, zf / p["z"]

    def panel(img, uv_groups, tag):
        im = Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8))
        im = im.resize((im.width * 3, im.height * 3), Image.NEAREST)
        d = ImageDraw.Draw(im)
        for uv, colr in uv_groups:
            for x, y in uv * 3:
                d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=colr, width=2)
        d.text((4, 2), tag, fill=(255, 255, 0))
        return np.asarray(im, dtype=np.float32) / 255.0

    MAG, CYA = (255, 0, 255), (0, 255, 255)
    uvA, zA = project_full(imgs[A], pts[grp], K, dist)
    uvB, zB = project_full(imgs[B], pts[grp], K, dist)
    uvK, zK = project_full(imgs[B], pts[blk], K, dist)
    pA, rA = zf_ratio(A, pts[grp]); pB, rB = zf_ratio(B, pts[grp])
    pK = project_gaussians(pts[blk], np.tile(np.eye(3) * 1e-8, (len(blk), 1, 1)), views[B])
    rawA, rawB = load_rgb(os.path.join(DATA, A)), load_rgb(os.path.join(DATA, B))
    imgA, _ = splat(project_gaussians(mu, cov, views[A]), col, opacity, views[A].H, views[A].W)
    imgB, _ = splat(project_gaussians(mu, cov, views[B]), col, opacity, views[B].H, views[B].W)
    pinhole = lambda p: np.stack([p["u"], p["v"]], 1)
    a, b = A[6:11], B[6:11]
    fig = f"occlusion_{a}_vs_{b}.png"
    save_rgb(os.path.join(OUT_D, fig),
             hstack([panel(rawA, [(uvA * scale, MAG)], f"{a} input"),
                     panel(imgA, [(pinhole(pA), MAG)], f"{a} gaussian"),
                     panel(rawB, [(uvB * scale, MAG), (uvK * scale, CYA)], f"{b} input"),
                     panel(imgB, [(pinhole(pB), MAG), (pinhole(pK), CYA)], f"{b} gaussian")]))
    med = lambda x: round(float(np.median(x)), 3)
    return {"method": "COLMAP 特征匹配 + 深度比较；高斯渲染前景深度作旁证",
            "params": {"min_track": min_track, "radius_fullres_px": rad, "depth_ratio": ratio,
                       "cluster_fullres_px": cluster},
            "per_pair": per_pair, "view_visible": A, "view_occluded": B,
            "n_group": int(len(grp)), "point3D_ids": [int(model["point_ids"][i]) for i in grp],
            "track_lengths": [int(track[i]) for i in grp],
            "n_blockers": int(len(blk)), "blocker_point3D_ids": [int(model["point_ids"][i]) for i in blk],
            "uv_in_visible_view_median": [med(uvA[:, 0] * scale), med(uvA[:, 1] * scale)],
            "uv_in_occluded_view_median": [med(uvB[:, 0] * scale), med(uvB[:, 1] * scale)],
            "z_visible_view_median": med(zA), "z_occluded_view_median": med(zB),
            "blocker_depth_in_occluded_view_median": med(zK),
            "color_median_rgb255": np.round(np.median(cols_all[grp], 0) * 255).astype(int).tolist(),
            "blocker_color_median_rgb255": np.round(np.median(cols_all[blk], 0) * 255).astype(int).tolist(),
            "gaussian_zfront_over_z_visible_median": med(rA), "gaussian_zfront_over_z_occluded_median": med(rB),
            "figure": f"outputs/diag/{fig}"}


def main():
    t_start = time.time()
    model, pts, cols, views, K, dist, scale = load_scene(DATA)
    # 随机种子固定：Python 内置 random（与 outputs/point_indices.txt 一致）
    sel = np.array(sorted(random.Random(SEED).sample(range(len(pts)),
                                                   min(N_POINTS, len(pts)))))
    idx_path = os.path.join(ROOT, "outputs", "point_indices.txt")
    if os.path.exists(idx_path):
        old = np.loadtxt(idx_path, dtype=int)
        assert old.shape == sel.shape and np.array_equal(old, sel), "point_indices.txt 与种子不一致"
    np.savetxt(idx_path, sel, fmt="%d")
    np.savetxt(os.path.join(ROOT, "outputs", "point3D_ids.txt"),
               model["point_ids"][sel], fmt="%d")
    mu, col = pts[sel], cols[sel]

    # σ = 0.6 × 采样点（3000 个）最近邻距离中位数：
    # 中位数对离群点稳健；取 0.6 使 3σ 半径≈1.8 倍点距，相邻高斯能连成面又不过度糊开
    nn = nn_dist(mu)
    sigma = 0.6 * float(np.median(nn))
    sigma_half = 0.6 * float(np.median(nn_dist(mu[::2])))   # 旧脚本的隔点抽样口径，仅作对照
    cov = np.tile(np.eye(3) * sigma ** 2, (len(mu), 1, 1))
    opacity = np.full(len(mu), OPACITY)

    rep_all = np.concatenate(list(reprojection_errors(model, pts, dist).values()))
    rep_nod = np.concatenate(list(reprojection_errors(model, pts, dist, use_dist=False).values()))
    rep_t = reprojection_errors(model, pts, dist, names=TARGETS)
    stats = {"seed": SEED, "rng": "random.Random(0).sample(range(12977), 3000)，下标按 point3D_id 升序",
             "n_points_total": int(len(pts)), "n_registered_images": len(model["images"]),
             "n_points": int(len(mu)), "sigma": round(sigma, 5),
             "sigma_rule": "0.6 × median nearest-neighbour distance of the 3000 sampled points",
             "nn_median": round(float(np.median(nn)), 5),
             "sigma_if_every_other_point": round(sigma_half, 5),
             "opacity": OPACITY, "z_near": 0.2, "cov2d_eps": 0.3, "background": [0, 0, 0],
             "scale": scale, "camera_full": {"model": "OPENCV", "size": [1080, 1920],
                                             "params": np.round(model["cameras"][1]["params"], 6).tolist()},
             "reprojection_px_fullres": {
                 "with_distortion_all": {"n": int(len(rep_all)), "median": round(float(np.median(rep_all)), 3),
                                         "p95": round(float(np.percentile(rep_all, 95)), 3)},
                 "without_distortion_all": {"median": round(float(np.median(rep_nod)), 3),
                                            "p95": round(float(np.percentile(rep_nod, 95)), 3)},
                 "targets_with_distortion": {k: {"n": int(len(v)), "median": round(float(np.median(v)), 3),
                                                 "p95": round(float(np.percentile(v, 95)), 3)}
                                             for k, v in rep_t.items()}}, "render_size": [views[TARGETS[0]].W, views[TARGETS[0]].H],
             "intrinsics_scaled": np.round(K, 4).tolist(),
             "distortion": None if dist is None else np.round(dist, 6).tolist(),
             "views": {}}
    print(f"[init] points={len(mu)} sigma={sigma:.4f} (every-other-point口径 {sigma_half:.4f}) "
          f"reproj med={np.median(rep_all):.3f}px", flush=True)

    # 1) 手算检查
    chk = checks.run()
    stats["hand_check"] = {
        "red_near_expected": [0.6, 0.0, 0.2], "red_near_got": chk["red_near"]["px"],
        "blue_near_expected": [0.3, 0.0, 0.5], "blue_near_got": chk["blue_near"]["px"],
        "reversed_order_got": chk["far_order_px"],
        "center_gap_px": round(chk["center_gap_px"], 9),
        "behind_camera_keep": chk["behind_keep"],
    }
    checks.assert_expected(chk)          # 不精确等于手算值就中断
    save_rgb(os.path.join(OUT_D, "handcheck_red_near.png"), resize_nearest(chk["red_near"]["image"], 3))
    save_rgb(os.path.join(OUT_D, "handcheck_blue_near.png"), resize_nearest(chk["blue_near"]["image"], 3))
    print("[check]", json.dumps(stats["hand_check"], ensure_ascii=False), flush=True)

    # 2) 三个视角
    for name in TARGETS:
        view = views[name]
        path = os.path.join(DATA, name)
        raw = load_rgb(path)
        und = undistort_image(path, view, dist)
        t0 = time.time()
        img, proj = render_view(mu, cov, col, opacity, view, order="near")
        dt = time.time() - t0
        sh, _ = shadow_image(mu, cov, col, opacity, view)
        _, written = splat(proj, col, opacity, view.H, view.W, order="near")
        tag = name.split(".")[0]
        save_rgb(os.path.join(OUT_R, f"{tag}_gaussian.png"), img)
        save_rgb(os.path.join(OUT_R, f"{tag}_points.png"), sh)
        save_rgb(os.path.join(OUT_C, f"{tag}_strip.png"),
                 hstack([draw_label(raw, "input"), draw_label(und, "undistorted"),
                         draw_label(sh, "point centers"), draw_label(img, "gaussian")]))
        ins = proj["keep"] & (proj["u"] >= 0) & (proj["u"] < view.W) & (proj["v"] >= 0) & (proj["v"] < view.H)
        stats["views"][name] = {"n_kept": int(proj["keep"].sum()),
                                "n_culled": int((~proj["keep"]).sum()),
                                "n_center_in_image": int(ins.sum()),
                                "coverage": round(float(written.mean()), 4),
                                "frac_near_black": near_black(img),
                                "psnr_vs_input": round(psnr(img, raw), 3),
                                "psnr_vs_undistorted": round(psnr(img, und), 3),
                                "mean_brightness_input": round(float(raw.mean()), 3),
                                "mean_brightness_render": round(float(img.mean()), 3),
                                "render_seconds": round(dt, 2)}
        # 对照：若把 3σ 包围盒截到 0.45·min(H,W)=60.75 px（旧实现），结果差多少
        img_cl, _ = splat(proj, col, opacity, view.H, view.W, max_radius=0.45)
        r_ = proj["radius"]; big = proj["keep"] & (r_ > 0.45 * min(view.H, view.W))
        hit = big & (proj["u"] + r_ > 0) & (proj["u"] - r_ < view.W) & (proj["v"] + r_ > 0) & (proj["v"] - r_ < view.H)
        dcl = np.abs(img - img_cl).max(2)
        stats["views"][name]["radius_clamp_ablation"] = {
            "n_radius_gt_60.75px": int(big.sum()), "n_of_those_box_reaches_image": int(hit.sum()),
            "n_pixels_changed": int((dcl > 0).sum()), "max_pixel_diff": round(float(dcl.max()), 4)}
        print(f"[render] {name} kept={int(proj['keep'].sum())} "
              f"psnr={stats['views'][name]['psnr_vs_input']:.2f}dB", flush=True)

    # 3) 单因素对照（frame_00060）
    view = views["frame_00060.png"]
    raw = load_rgb(os.path.join(DATA, "frame_00060.png"))
    ref, proj = render_view(mu, cov, col, opacity, view)
    variants = {}
    for tag, k in (("sigma_x0.5", 0.5), ("sigma_x2", 2.0)):
        c2 = np.tile(np.eye(3) * (sigma * k) ** 2, (len(mu), 1, 1))
        variants[tag], _ = render_view(mu, c2, col, opacity, view)
        save_rgb(os.path.join(OUT_C, f"00060_{tag}.png"), variants[tag])
    variants["order_far"], _ = render_view(mu, cov, col, opacity, view, order="far")
    save_rgb(os.path.join(OUT_C, "00060_order_far.png"), variants["order_far"])

    save_rgb(os.path.join(OUT_C, "00060_factor_sigma.png"),
             hstack([draw_label(ref, "sigma base"), draw_label(variants["sigma_x0.5"], "sigma x0.5"),
                     draw_label(variants["sigma_x2"], "sigma x2")]))
    save_rgb(os.path.join(OUT_C, "00060_factor_order.png"),
             hstack([draw_label(ref, "near->far"), draw_label(variants["order_far"], "far->near")]))

    diff = np.abs(ref - variants["order_far"]).sum(2)
    ky, kx = np.unravel_index(int(np.argmax(box_mean(diff, 17))), diff.shape)
    y0 = int(np.clip(ky - 24, 0, ref.shape[0] - 48))
    x0 = int(np.clip(kx - 24, 0, ref.shape[1] - 48))
    crop = lambda im: resize_nearest(im[y0:y0 + 48, x0:x0 + 48], 5)
    save_rgb(os.path.join(OUT_D, "00060_order_crop.png"),
             hstack([draw_label(crop(raw), "input"), draw_label(crop(ref), "sorted"),
                     draw_label(crop(variants["order_far"]), "reversed")]))
    stats["order_swap"] = {"max_abs_diff_per_channel": round(float(np.abs(ref - variants["order_far"]).max()), 4),
                           "max_abs_diff_sum": round(float(diff.max()), 4),
                           "frac_pixels_diff_gt_0.01": round(float((np.abs(ref - variants["order_far"]).max(2) > 0.01).mean()), 4),
                           "psnr_sorted_vs_input": round(psnr(ref, raw), 3),
                           "psnr_reversed_vs_input": round(psnr(variants["order_far"], raw), 3),
                           "mean_abs_diff": round(float(diff.mean()), 6),
                           "crop_xywh": [int(x0), int(y0), 48, 48],
                           "psnr_sorted_vs_reversed": round(psnr(ref, variants["order_far"]), 3)}
    und60 = undistort_image(os.path.join(DATA, "frame_00060.png"), view, dist)
    cov_of = {}
    for tag, k in (("x0.5", 0.5), ("x1", 1.0), ("x2", 2.0)):
        c2 = np.tile(np.eye(3) * (sigma * k) ** 2, (len(mu), 1, 1))
        _, wr = splat(project_gaussians(mu, c2, view), col, opacity, view.H, view.W)
        cov_of[tag] = round(float(wr.mean()), 4)
    vimg = {"x0.5": variants["sigma_x0.5"], "x1": ref, "x2": variants["sigma_x2"]}
    stats["sigma_sweep"] = {
        "note": "原图没有近黑像素；PSNR 主要随渲染里的近黑空洞占比变化，最优增益对齐亮度后差距仍在，不代表几何更准",
        "mean_brightness_input": round(float(raw.mean()), 3),
        "mean_brightness": {k: round(float(v.mean()), 3) for k, v in vimg.items()},
        "coverage": cov_of,
        "frac_near_black_input": near_black(raw),
        "frac_near_black": {k: near_black(v) for k, v in vimg.items()},
        "psnr_vs_input_ls_gain": {k: ls_gain_psnr(v, raw)[0] for k, v in vimg.items()},
        "ls_gain": {k: ls_gain_psnr(v, raw)[1] for k, v in vimg.items()},
        "sigma_values": {"x0.5": round(sigma * 0.5, 5), "x1": round(sigma, 5), "x2": round(sigma * 2, 5)},
        "psnr_vs_base": {"x0.5": round(psnr(ref, variants["sigma_x0.5"]), 3),
                         "x2": round(psnr(ref, variants["sigma_x2"]), 3)},
        "psnr_vs_input": {"x0.5": round(psnr(variants["sigma_x0.5"], raw), 3), "x1": round(psnr(ref, raw), 3),
                          "x2": round(psnr(variants["sigma_x2"], raw), 3)},
        "psnr_vs_undistorted": {"x0.5": round(psnr(variants["sigma_x0.5"], und60), 3), "x1": round(psnr(ref, und60), 3),
                                "x2": round(psnr(variants["sigma_x2"], und60), 3)}}

    # 3b) 排序差异 × 深度断裂：在"同一像素上叠着深度相差 1.5 倍以上的高斯"的区域里找排序差异最大处
    tr60 = trace(project_gaussians(mu, cov, view), opacity, view.H, view.W)
    span = np.where(np.isfinite(tr60["zmin"]), tr60["zmax"] / np.maximum(tr60["zmin"], 1e-6), 1.0)
    # 遮挡轮廓：前景深度在相邻像素间跳变超过 1.5 倍（物体边缘），而不是大近景斑整片盖住远处
    lz = np.log(np.where(np.isfinite(tr60["zfront"]), tr60["zfront"], 100.0))
    jump = np.zeros_like(lz, dtype=bool)
    jump[:, 1:] |= np.abs(np.diff(lz, axis=1)) > np.log(1.5)
    jump[1:, :] |= np.abs(np.diff(lz, axis=0)) > np.log(1.5)
    contour = box_mean(jump.astype(np.float32), 5) > 0
    score = box_mean(diff * contour, 17)
    sy, sx = slice(max(0, y0 - 24), y0 + 72), slice(max(0, x0 - 24), x0 + 72)
    score[sy, sx] = 0                        # 与"差异最大区域"错开，给出第二个位置
    ey, ex = np.unravel_index(int(np.argmax(score)), diff.shape)
    ey0 = int(np.clip(ey - 24, 0, ref.shape[0] - 48)); ex0 = int(np.clip(ex - 24, 0, ref.shape[1] - 48))
    zf = tr60["zfront"]; zfin = np.isfinite(zf)
    lo, hi = np.percentile(zf[zfin], [2, 98])
    zvis = np.where(zfin, 1 - np.clip((zf - lo) / (hi - lo), 0, 1), 0)[:, :, None].repeat(3, 2)
    cropE = lambda im: resize_nearest(im[ey0:ey0 + 48, ex0:ex0 + 48], 5)
    save_rgb(os.path.join(OUT_D, "00060_order_crop_edge.png"),
             hstack([draw_label(cropE(und60), "undistorted"), draw_label(cropE(ref), "sorted"),
                     draw_label(cropE(variants["order_far"]), "reversed"),
                     draw_label(cropE(zvis), "depth: white=near")]))
    dE = np.abs(ref - variants["order_far"])[ey0:ey0 + 48, ex0:ex0 + 48]
    stats["order_swap"]["edge_crop_xywh"] = [ex0, ey0, 48, 48]
    stats["order_swap"]["edge_crop_max_diff"] = round(float(dE.max()), 4)
    stats["order_swap"]["edge_crop_mean_diff"] = round(float(dE.mean()), 4)
    stats["order_swap"]["edge_crop_contour_frac"] = round(float(jump[ey0:ey0 + 48, ex0:ex0 + 48].mean()), 3)
    stats["order_swap"]["edge_crop_depth_span_median"] = round(float(np.median(span[ey0:ey0 + 48, ex0:ex0 + 48])), 3)

    # 3c) 步骤 a：相机换位置后的遮挡变化（在三视角的全部有序对里自动挑最大的一簇）
    occ = occlusion_change(model, pts, cols, track_lengths(model), mu, cov, col, opacity,
                           views, dist, TARGETS)
    stats["occlusion_change"] = occ

    # 4) 诊断
    sh, proj = shadow_image(mu, cov, col, opacity, view)
    save_rgb(os.path.join(OUT_D, "00060_center_overlay.png"),
             hstack([draw_label(raw, "input"), draw_label(sh, "centers"),
                     draw_label(0.5 * raw + 0.5 * sh, "overlay")]))

    keep = proj["keep"]
    order = np.argsort(proj["z"][keep])
    zk = proj["z"][keep][order]
    uk, vk, rk = proj["u"][keep][order], proj["v"][keep][order], proj["radius"][keep][order]
    with open(os.path.join(OUT_D, "depth_order_log.txt"), "w") as f:
        f.write("frame_00060 深度排序（近 -> 远），前 20 个\n")
        f.write("rank\tz\tu(px)\tv(px)\tradius(px)\n")
        for r in range(min(20, len(order))):
            f.write(f"{r}\t{zk[r]:.4f}\t{uk[r]:.2f}\t{vk[r]:.2f}\t{rk[r]:.2f}\n")
        mono = bool(np.all(np.diff(zk) >= 0))
        assert mono, "深度排序不是近->远"
        f.write(f"\n排序方向检查（全部 {len(zk)} 个）: z 单调递增 = {mono}\n")
        f.write(f"参与渲染 {len(order)} 个，剔除 {len(mu) - len(order)} 个"
                f"（z<=0.2 或二维协方差退化）\n")

    _, written = splat(project_gaussians(mu, cov, view), col, opacity, view.H, view.W)
    stats["coverage"] = round(float(written.mean()), 4)
    stats["z_range"] = [round(float(zk.min()), 3), round(float(zk.max()), 3)]
    stats["radius_px"] = {"median": round(float(np.median(rk)), 3),
                          "p95": round(float(np.percentile(rk, 95)), 3)}
    print(f"[diag] coverage={stats['coverage']*100:.1f}% z={stats['z_range']} "
          f"radius_med={stats['radius_px']['median']}", flush=True)

    stats["total_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(ROOT, "outputs", "run_stats.json"), "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("[done] outputs/run_stats.json", flush=True)


if __name__ == "__main__":
    main()
