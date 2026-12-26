"""[INPUT] run_all 的场景、投影、合成与去畸变函数。
[OUTPUT] outputs/refine 中的选参表、跨视角对照表和四联图。
[POS] 在原始 3000 点实验之外检验采样密度与局部尺度。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import csv
import os
from pathlib import Path
import random
import numpy as np
from gsplat.render import project_gaussians, splat
from run_all import (DATA, ROOT, SEED, OPACITY, TARGETS, hstack, load_scene,
                     near_black, nn_dist, psnr, render_view, save_rgb, undistort_image)


def contrast(rgb):
    gray = rgb @ np.array([.299, .587, .114])
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
           + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    return float(np.abs(lap).mean())


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    out = Path(ROOT) / "outputs" / "refine"
    out.mkdir(parents=True, exist_ok=True)
    _, pts, colors, views, _, dist, _ = load_scene(DATA)
    samples = {}
    for n in (3000, 6000, len(pts)):
        ids = sorted(random.Random(SEED).sample(range(len(pts)), n))
        nn = nn_dist(pts[ids])
        if n == 3000:
            scale = .6 * np.median(nn)
        samples[n] = (pts[ids], colors[ids], np.clip(nn / np.median(nn), .5, 2.))

    def test(name, params):
        n, mode, k, cap = params
        ref = undistort_image(os.path.join(DATA, name), views[name], dist)
        xyz, rgb, ratios = samples[n]
        sigma = scale * k * (ratios if mode == "local" else np.ones(n))
        cov = np.eye(3)[None] * sigma[:, None, None] ** 2
        view = views[name]
        if cap:
            proj = project_gaussians(xyz, cov, view)
            # 同步缩放协方差和包围盒，保持完整的三倍标准差支持域。
            ratio = np.minimum(1., cap * 3 / np.maximum(proj["radius"], 1e-9))
            proj["cov2d"] *= ratio[:, None, None] ** 2
            proj["radius"] *= ratio
            img, _ = splat(proj, rgb, np.full(n, OPACITY), view.H, view.W)
        else:
            img, _ = render_view(xyz, cov, rgb, np.full(n, OPACITY), view)
        assert np.isfinite(img).all()
        row = dict(view=name, n=n, mode=mode, k=k, cap=cap, base_sigma=scale,
                   psnr=psnr(img, ref), black=near_black(img),
                   lap=contrast(img), ref_lap=contrast(ref))
        return row, img, ref

    candidates = [(n, mode, k, cap) for n in samples for mode in ("fixed", "local")
                  for k in (1., 1.5, 2., 2.5, 3.) for cap in (0, 3, 5, 8, 12)]
    search = [test(TARGETS[1], c)[0] for c in candidates]
    write(out / "search.csv", search)
    smooth = max(range(len(search)), key=lambda i: search[i]["psnr"] if not search[i]["cap"] else -1)
    eligible = [i for i, r in enumerate(search) if r["lap"] >= .5 * search[0]["lap"]]
    winner = candidates[max(eligible, key=lambda i: search[i]["psnr"])]
    rows = []
    for name in TARGETS:
        base, before, ref = test(name, candidates[0])
        best, after, _ = test(name, winner)
        flat, blurred, _ = test(name, candidates[smooth])
        rows.extend([base, flat, best])
        save_rgb(str(out / name), hstack([ref, before, blurred, after]))
        print(base, best)
    write(out / "views.csv", rows)


if __name__ == "__main__":
    main()
