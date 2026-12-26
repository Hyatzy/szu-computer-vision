# [INPUT] 解析中心值及前向渲染器
# [OUTPUT] 黑底、非黑底、深度顺序与背面剔除测试
# [POS] 渲染器回归检验
# [PROTOCOL]: Update this header on change, then check CLAUDE.md
"""可手算的检查：两个高斯投影中心重合时的 alpha 合成。

解析预期（前向合成 C += T·α·c，T ← T·(1-α)，黑背景）：
  近红 α=0.6 先合成 -> C = 0.6·red, T = 0.4
  远蓝 α=0.5 后合成 -> C += 0.4·0.5·blue = 0.2·blue
  结果 (0.6, 0, 0.2)
交换前后顺序（蓝近 α=0.5，红远 α=0.6）：
  近蓝先合成 -> C = 0.5·blue, T = 0.5
  远红后合成 -> C += 0.5·0.6·red = 0.3·red
  结果 (0.3, 0, 0.5)
"""
from __future__ import annotations

import numpy as np

from .colmap_io import View
from .render import project_gaussians, splat

W = H = 128
F = 200.0


def _view():
    K = np.array([[F, 0, 64.0], [0, F, 64.0], [0, 0, 1.0]])
    return View("synthetic", np.eye(3), np.zeros(3), K, W, H, None)


def _pair(z_near=2.0, z_far=3.0, cx_px=64.5, cy_px=64.5):
    """两个高斯放在同一像素射线上，投影中心严格落在同一像素中心。"""
    x = (cx_px - 64.0) / F            # 归一化偏移
    y = (cy_px - 64.0) / F
    pts = np.array([[x * z_near, y * z_near, z_near],
                    [x * z_far, y * z_far, z_far]])
    colors = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return pts, colors


def run(z_near=2.0, z_far=3.0, a_red=0.6, a_blue=0.5):
    view = _view()
    pts, colors = _pair(z_near, z_far)
    cov = np.tile(np.eye(3) * 0.02 ** 2, (2, 1, 1))
    out = {}

    for tag, op in (("red_near", np.array([a_red, a_blue])),
                    ("blue_near", np.array([a_blue, a_red]))):
        if tag == "blue_near":                     # 交换前后：蓝放近处
            p, c = pts, colors[[1, 0]].copy()
        else:
            p, c = pts, colors
        proj = project_gaussians(p, cov, view)
        img, _ = splat(proj, c, op, H, W, bg=(0, 0, 0), order="near")
        val = img[int(np.floor(64.5)), int(np.floor(64.5))]
        out[tag] = dict(px=val.round(6).tolist(), image=img,
                        centers=np.stack([proj["u"], proj["v"]], 1).round(6).tolist())

    # 非黑背景：中心剩余透射率 0.2，远离两个高斯处只剩背景。
    bg=np.array([.2,.3,.4])
    check,_=splat(project_gaussians(pts,cov,view),colors,np.array([.6,.5]),H,W,bg=bg)
    np.testing.assert_allclose(check[0,0],bg)
    np.testing.assert_allclose(check[64,64],[.64,.06,.28])
    # 投影中心是否真重合
    proj = project_gaussians(pts, cov, view)
    out["center_gap_px"] = float(np.hypot(proj["u"][0] - proj["u"][1],
                                          proj["v"][0] - proj["v"][1]))

    # 相机后方的点必须被剔除
    behind = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.1], [0.0, 0.0, 2.0]])
    pj = project_gaussians(behind, np.tile(np.eye(3) * 0.02 ** 2, (3, 1, 1)), view)
    out["behind_keep"] = pj["keep"].tolist()

    # 反向排序应给出不同结果（用来证明排序确实生效）
    proj = project_gaussians(pts, cov, view)
    img_far, _ = splat(proj, colors, np.array([a_red, a_blue]), H, W,
                       bg=(0, 0, 0), order="far")
    out["far_order_px"] = img_far[int(np.floor(64.5)), int(np.floor(64.5))].round(6).tolist()
    return out


EXPECTED = {"red_near": [0.6, 0.0, 0.2], "blue_near": [0.3, 0.0, 0.5],
            "behind_keep": [False, False, True]}


def assert_expected(r, tol=1e-9):
    """手算值必须精确复现，否则直接报错。"""
    for k in ("red_near", "blue_near"):
        got = np.asarray(r[k]["px"]); exp = np.asarray(EXPECTED[k])
        assert np.max(np.abs(got - exp)) < tol, f"{k}: got {got}, expected {exp}"
    assert r["behind_keep"] == EXPECTED["behind_keep"], r["behind_keep"]
    assert r["center_gap_px"] < 1e-9, r["center_gap_px"]


if __name__ == "__main__":
    r = run()
    assert_expected(r)
    for k in ("red_near", "blue_near", "far_order_px", "center_gap_px", "behind_keep"):
        print(k, r[k] if k != "red_near" and k != "blue_near" else r[k]["px"])
