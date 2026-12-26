"""读取 COLMAP 稀疏重建，构造渲染所需的相机与点云。

坐标系约定（COLMAP）：Xc = R @ Xw + t，相机朝 +Z 方向看。
内参为 OPENCV 模型 (fx, fy, cx, cy, k1, k2, p1, p2)，按图像缩放比例同步缩放。
"""
from __future__ import annotations

import numpy as np

from .colmap_bin import read_model


class View:
    """一个已注册视角：外参、内参、图像尺寸、畸变系数。"""

    def __init__(self, name, R, t, K, W, H, dist):
        self.name = name
        self.R = np.asarray(R, dtype=float)
        self.t = np.asarray(t, dtype=float)
        self.K = np.asarray(K, dtype=float)
        self.W = int(W)
        self.H = int(H)
        self.dist = None if dist is None else np.asarray(dist, dtype=float)

    def __repr__(self):
        return f"<View {self.name} {self.W}x{self.H} t={np.round(self.t,3).tolist()}>"


def load_scene(model_dir, image_width=135):
    """载入重建（纯 NumPy 解析二进制，不需要 pycolmap）；缩放内参到渲染分辨率。

    三维点按 point3D_id 升序排列，point_indices.txt 中的下标即指这个顺序。
    返回 (model, points_world, colors, views_by_name, K, dist, scale)，
    model = dict(cameras, images, point_ids, K_full, lut)。
    """
    cams, imgs, (pids, xyz, rgb, _err) = read_model(str(model_dir))
    assert len(cams) == 1, "本实验只有一台相机"
    cam = next(iter(cams.values()))
    scale = image_width / float(cam["width"])
    fx, fy, cx, cy = cam["params"][:4]
    # 内参随图像等比缩放（像素原点在左上角像素的角点，像素中心为 +0.5）
    K = np.array([[fx * scale, 0.0, cx * scale],
                  [0.0, fy * scale, cy * scale],
                  [0.0, 0.0, 1.0]])
    K_full = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    dist = np.asarray(cam["params"][4:], dtype=float) if len(cam["params"]) > 4 else None

    points = xyz.astype(float)
    colors = rgb.astype(float) / 255.0

    W = int(round(cam["width"] * scale))
    H = int(round(cam["height"] * scale))
    views = {}
    for img in imgs.values():
        views[img["name"]] = View(img["name"], img["R"], img["t"], K, W, H, dist)
    lut = {int(i): n for n, i in enumerate(pids)}      # point3D_id -> 下标
    model = dict(cameras=cams, images=imgs, point_ids=pids, K_full=K_full, lut=lut)
    return model, points, colors, views, K, dist, scale


def project_full(img, X, K, dist, use_dist=True):
    """世界点投到一张已注册图的全分辨率像素坐标（含 OPENCV 畸变），返回 (uv, z)。"""
    from .imaging import _distort
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        Xc = X @ img["R"].T + img["t"]       # Accelerate 假警告，结果在下面断言有限
    assert np.isfinite(Xc).all()
    z = Xc[:, 2]
    x, y = Xc[:, 0] / z, Xc[:, 1] / z
    if use_dist and dist is not None:
        x, y = _distort(x, y, dist)
    return np.stack([K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]], 1), z


def observations(model, img):
    """一张图里 COLMAP 实际匹配到的三维点：返回 (点在 points 中的下标, 全分辨率二维坐标)。"""
    lut = model["lut"]
    m = img["point3D_ids"] >= 0
    return np.array([lut[int(i)] for i in img["point3D_ids"][m]], dtype=int), img["xy"][m]


def track_lengths(model):
    """每个三维点被多少张图观测到（按 points 顺序）。轨迹越长，三角化越可靠。"""
    n = np.zeros(len(model["point_ids"]), dtype=int)
    for img in model["images"].values():
        idx, _ = observations(model, img)
        np.add.at(n, idx, 1)
    return n


def reprojection_errors(model, points, dist, names=None, use_dist=True):
    """用全分辨率内参把稀疏点投回各图，和 COLMAP 的 points2D（全分辨率像素坐标）比较。"""
    out = {}
    for img in model["images"].values():
        if names is not None and img["name"] not in names:
            continue
        idx, xy = observations(model, img)
        uv, _ = project_full(img, points[idx], model["K_full"], dist, use_dist)
        e = np.linalg.norm(uv - xy, axis=1)
        assert np.isfinite(e).all(), img["name"]
        out[img["name"]] = e
    return out


def undistort_image(path, view, dist):
    """用缩放后的内参与原畸变系数去畸变（低分辨率图同样适用）。"""
    from .imaging import load_rgb, undistort
    return undistort(load_rgb(path), view.K, dist)


def look_at_view(name, eye, target, up=(0, 1, 0), K=None, W=135, H=240):
    """给定世界坐标机位，构造一个 View（用于检验位姿方向）。"""
    eye = np.asarray(eye, float)
    fwd = np.asarray(target, float) - eye
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(up, float)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)          # 图像 y 轴向下
    R = np.stack([right, down, fwd], axis=0)   # 世界->相机
    t = -R @ eye
    return View(name, R, t, K, W, H, None)
