"""
[INPUT]: 依赖 panorama_stitch（老师基础示例）的 ORB 特征提取、比值 + 双向匹配、
         曝光增益羽化融合与最大内接矩形；依赖 OpenCV 的 RANSAC 单应与 remap
[OUTPUT]: stitch_wide() 宽视角全景；PairEvidence、WideResult 两个结果类型；
          exif_info() 读相机型号与等效焦距
[POS]: code/ 的改进方案核心。基础示例把所有图投到中间图的平面上，视角一宽两端被拉伸；
       本文件改为"相机绕光心旋转"模型，估计焦距和每张图的旋转，再投到柱面或球面上。
       run_compare.py 调用它，与基础示例在同一组原图上对照。
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from panorama_stitch.contracts import StitchOptions
from panorama_stitch.features import FeatureSet, extract_features, match_pair
from panorama_stitch.render import CropRect, _largest_rectangle, blend_panorama

PROJECTIONS = ("cylindrical", "spherical", "plane")


# ---------------------------------------------------------------- 数据类型

@dataclass
class PairEvidence:
    """相邻一对图的匹配证据，坐标都是原图像素。"""

    index: int
    H: np.ndarray                 # 左图 -> 右图的单应
    left_pts: np.ndarray          # 双向一致匹配点 (N,2)
    right_pts: np.ndarray
    inliers: np.ndarray           # RANSAC 内点布尔掩码 (N,)
    candidate_count: int
    ratio_count: int
    mutual_count: int
    median_h_error: float         # 单应模型下内点重投影误差中位数（分析尺度像素，与基础示例同口径）

    @property
    def inlier_count(self) -> int:
        return int(self.inliers.sum())

    @property
    def inlier_ratio(self) -> float:
        return self.inlier_count / max(1, len(self.inliers))


@dataclass
class WideResult:
    image: np.ndarray             # 裁剪后的全景
    full: np.ndarray              # 未裁剪的融合画布
    valid: np.ndarray             # 画布有效像素掩码
    crop: CropRect
    layers: tuple                 # 每张图在画布上的 (图像, 掩码)
    rotations: list               # 每张图的旋转矩阵（世界 -> 相机）
    focal: float                  # 平差后焦距（原图像素）
    centers: list                 # 每张图主点
    scale: float                  # 画布每弧度（或每单位切平面）的像素数
    offset: tuple                 # 画布左上角对应的 (u0, v0)
    projection: str
    pairs: list
    info: dict                    # 焦距来源、平差前后误差等数值


# ---------------------------------------------------------------- EXIF 与焦距

def exif_info(path: str | Path, shape: tuple[int, int]) -> dict:
    """读相机型号、拍摄时间、35 mm 等效焦距；换算成本图的像素焦距。"""

    out: dict = {"file": Path(path).name}
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            sub = exif.get_ifd(0x8769)
    except OSError:
        return out
    out["make"] = str(exif.get(0x010F, "")).strip("\x00 ")
    out["model"] = str(exif.get(0x0110, "")).strip("\x00 ")
    out["datetime"] = str(sub.get(0x9003, exif.get(0x0132, ""))).strip("\x00 ")
    f35 = sub.get(0xA405)
    fmm = sub.get(0x920A)
    if fmm:
        out["focal_mm"] = float(fmm)
    if f35:
        h, w = shape
        out["focal_35mm"] = float(f35)
        # 等效焦距按对角线换算：f_px = f35 * 图像对角线 / 43.27 mm
        out["focal_px"] = float(f35) * math.hypot(w, h) / math.hypot(36.0, 24.0)
    return out


def focal_from_homography(H: np.ndarray, c0: np.ndarray, c1: np.ndarray) -> float | None:
    """Shum & Szeliski 的纯旋转焦距估计（OpenCV autocalib 同一公式）。

    OpenCV 的 Python 绑定 cv2.detail.focalsFromHomography 不返回输出参数，这里按原公式重写。
    H 先换到以主点为原点的坐标里。
    """

    T0 = np.array([[1, 0, c0[0]], [0, 1, c0[1]], [0, 0, 1]], float)
    T1i = np.array([[1, 0, -c1[0]], [0, 1, -c1[1]], [0, 0, 1]], float)
    h = (T1i @ H @ T0).ravel()
    h = h / h[8]

    def pick(d1: float, d2: float, v1: float, v2: float) -> float | None:
        if v1 < v2:
            v1, v2 = v2, v1
        if v1 > 0 and v2 > 0:
            return math.sqrt(v1 if abs(d1) > abs(d2) else v2)
        return math.sqrt(v1) if v1 > 0 else None

    d1 = h[6] * h[7]
    d2 = (h[7] - h[6]) * (h[7] + h[6])
    f1 = None
    if d1 != 0 and d2 != 0:
        f1 = pick(d1, d2, -(h[0] * h[1] + h[3] * h[4]) / d1,
                  (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2)
    d1 = h[0] * h[3] + h[1] * h[4]
    d2 = h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    f0 = None
    if d1 != 0 and d2 != 0:
        f0 = pick(d1, d2, -h[2] * h[5] / d1, (h[5] ** 2 - h[2] ** 2) / d2)
    if f0 and f1:
        return math.sqrt(f0 * f1)
    return None


# ---------------------------------------------------------------- 相邻对匹配

def match_adjacent(
    features: Sequence[FeatureSet], options: StitchOptions, closed: bool = False
) -> list[PairEvidence]:
    """复用基础示例的匹配；RANSAC 自己调，保留全部候选，便于诊断失败例。"""

    pairs = []
    count = len(features) if closed else len(features) - 1
    for i in range(count):
        a, b = features[i], features[(i + 1) % len(features)]
        m = match_pair(a, b, options=options, pair_index=i)
        src = a.points[m.left_indices].astype(np.float64)
        dst = b.points[m.right_indices].astype(np.float64)
        sa, sb = a.analysis_scale, b.analysis_scale
        Ha, mask = cv2.findHomography(src * sa, dst * sb, cv2.RANSAC, options.ransac_threshold_px)
        if Ha is None:
            raise RuntimeError(f"第 {i + 1}、{i + 2} 张之间 RANSAC 失败")
        inl = mask.ravel().astype(bool)
        proj = cv2.perspectiveTransform((src * sa).reshape(1, -1, 2), Ha)[0]
        err = np.linalg.norm(proj - dst * sb, axis=1)
        H = np.diag([1 / sb, 1 / sb, 1]) @ Ha @ np.diag([sa, sa, 1])
        pairs.append(PairEvidence(
            index=i, H=H / H[2, 2], left_pts=src, right_pts=dst, inliers=inl,
            candidate_count=m.candidate_count, ratio_count=m.ratio_match_count,
            mutual_count=m.mutual_match_count, median_h_error=float(np.median(err[inl])),
        ))
    return pairs


# ---------------------------------------------------------------- 旋转初值与光束平差

def _nearest_rotation(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def _K(f: float, c: np.ndarray) -> np.ndarray:
    return np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]], float)


def initial_rotations(pairs, f, centers, n, anchor) -> list[np.ndarray]:
    """由相邻单应求相对旋转：H ~ K R_j R_i^T K^-1，取最近的正交矩阵后沿链累乘。"""

    R = [np.eye(3) for _ in range(n)]
    for p in pairs[: n - 1]:
        i, j = p.index, p.index + 1
        rel = _nearest_rotation(np.linalg.inv(_K(f, centers[j])) @ p.H @ _K(f, centers[i]))
        R[j] = rel @ R[i]
    ref = R[anchor].T
    return [r @ ref for r in R]          # 以锚图为世界坐标系


def _residuals(params, pairs_data, centers, n, anchor):
    f = math.exp(params[-1])
    R, k = [], 0
    for i in range(n):
        if i == anchor:
            R.append(np.eye(3))
        else:
            R.append(cv2.Rodrigues(params[k:k + 3])[0])
            k += 3
    out = []
    for i, j, xi, xj in pairs_data:
        for (a, b, pa, pb) in ((i, j, xi, xj), (j, i, xj, xi)):
            ray = np.column_stack([(pa - centers[a]) / f, np.ones(len(pa))])
            cam = ray @ R[a] @ R[b].T            # (R_b R_a^T ray^T)^T
            proj = f * cam[:, :2] / cam[:, 2:3] + centers[b]
            bad = cam[:, 2] <= 1e-6
            proj[bad] = pb[bad] + 1e3           # 投到背面的点给大残差
            out.append((proj - pb).ravel())
    return np.concatenate(out)


def bundle_adjust(pairs, R0, f0, centers, anchor, max_points=250, iters=60):
    """Levenberg–Marquardt 联合优化每张图的旋转向量与公共焦距（锚图固定）。

    残差为双向重投影误差（像素）。参数不多（3(n-1)+1 个），雅可比用中心差分即可。
    """

    n = len(R0)
    data = []
    for p in pairs:
        idx = np.flatnonzero(p.inliers)
        if len(idx) > max_points:                     # 均匀抽样，结果可复现
            idx = idx[np.linspace(0, len(idx) - 1, max_points).astype(int)]
        data.append((p.index, (p.index + 1) % n, p.left_pts[idx], p.right_pts[idx]))
    x = np.concatenate([cv2.Rodrigues(R0[i])[0].ravel() for i in range(n) if i != anchor]
                       + [np.array([math.log(f0)])])

    def fun(v):
        with np.errstate(all="ignore"):
            r_ = _residuals(v, data, centers, n, anchor)
        return np.where(np.isfinite(r_), r_, 1e6)

    r = fun(x)
    cost0 = cost = float(r @ r)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(r), len(x)))
        for c in range(len(x)):
            e = 1e-6 * max(1.0, abs(x[c]))
            d = np.zeros_like(x)
            d[c] = e
            J[:, c] = (fun(x + d) - fun(x - d)) / (2 * e)
        A, g = J.T @ J, J.T @ r
        improved = False
        while lam < 1e10:
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), g)
            rn = fun(x + step)
            cn = float(rn @ rn)
            if cn < cost:
                x, r, gain, cost = x + step, rn, cost - cn, cn
                lam = max(lam / 3, 1e-12)
                improved = True
                break
            lam *= 4
        if not improved or gain < 1e-9 * cost:
            break
    R, k = [], 0
    for i in range(n):
        if i == anchor:
            R.append(np.eye(3))
        else:
            R.append(cv2.Rodrigues(x[k:k + 3])[0])
            k += 3
    m = len(r) // 2
    return R, math.exp(x[-1]), {
        "rms_before_px": math.sqrt(cost0 / m), "rms_after_px": math.sqrt(cost / m),
        "median_after_px": float(np.median(np.linalg.norm(r.reshape(-1, 2), axis=1))),
    }


def wave_correct(R: list[np.ndarray]) -> list[np.ndarray]:
    """波形校正（Brown & Lowe 2007）：找与各相机 x 轴都最垂直的方向作为竖直方向，

    让全景的地平线变直。相机 x 轴在世界坐标中是 R 的第一行。
    """

    xs = np.array([r[0] for r in R])
    vals, vecs = np.linalg.eigh(xs.T @ xs)
    down = vecs[:, 0]
    if vals[1] < 0.02 * len(R):
        # 各相机 x 轴几乎同向（总转角很小）时最小特征向量不唯一，
        # 在两个最小特征向量张成的平面里取最接近平均竖直方向的那个
        y = sum(r[1] for r in R)
        down = vecs[:, :2] @ (vecs[:, :2].T @ y)
        down /= np.linalg.norm(down)
    if down @ sum(r[1] for r in R) < 0:           # 让 y 轴朝下，和图像坐标一致
        down = -down
    z = sum(r[2] for r in R)
    z = z - (z @ down) * down
    z /= np.linalg.norm(z)
    W = np.vstack([np.cross(down, z), down, z])  # 新世界坐标轴（行）
    return [r @ W.T for r in R]


# ---------------------------------------------------------------- 投影与重采样

def rays_to_uv(d: np.ndarray, projection: str) -> np.ndarray:
    """世界方向 -> 投影面坐标（未乘尺度）。"""

    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    if projection == "plane":
        return np.stack([x / z, y / z], -1)
    rho = np.hypot(x, z)
    theta = np.arctan2(x, z)
    if projection == "cylindrical":
        return np.stack([theta, y / rho], -1)
    return np.stack([theta, np.arctan2(y, rho)], -1)


def uv_to_rays(u: np.ndarray, v: np.ndarray, projection: str) -> np.ndarray:
    if projection == "plane":
        return np.stack([u, v, np.ones_like(u)], -1)
    if projection == "cylindrical":
        return np.stack([np.sin(u), v, np.cos(u)], -1)
    cv_ = np.cos(v)
    return np.stack([np.sin(u) * cv_, np.sin(v), np.cos(u) * cv_], -1)


def border_points(h: int, w: int, k: int = 64) -> np.ndarray:
    t = np.linspace(0, 1, k)
    xs, ys = (w - 1) * t, (h - 1) * t
    return np.concatenate([
        np.column_stack([xs, np.zeros(k)]), np.column_stack([np.full(k, w - 1), ys]),
        np.column_stack([xs[::-1], np.full(k, h - 1)]), np.column_stack([np.zeros(k), ys[::-1]]),
    ])


def image_to_uv(pts, R, f, c, projection) -> np.ndarray:
    ray = np.column_stack([(pts - c) / f, np.ones(len(pts))]) @ R   # R^T 作用在列向量上
    return rays_to_uv(ray, projection)


def render(images, R, f, centers, projection, max_megapixels, options):
    """自己实现的投影：对画布上每个像素反算世界方向，再投回第 i 张原图取样（cv2.remap）。"""

    boxes = []
    for img, r, c in zip(images, R, centers):
        uv = image_to_uv(border_points(*img.shape[:2]), r, f, c, projection)
        boxes.append((uv.min(0), uv.max(0)))
    lo = np.min([b[0] for b in boxes], 0)
    hi = np.max([b[1] for b in boxes], 0)
    span = hi - lo
    scale = min(f, math.sqrt(max_megapixels * 1e6 / (span[0] * span[1])))
    W, H = int(math.ceil(span[0] * scale)), int(math.ceil(span[1] * scale))
    u0, v0 = lo * scale
    layers = []
    for img, r, c, (blo, bhi) in zip(images, R, centers, boxes):
        x0, y0 = int(math.floor(blo[0] * scale - u0)), int(math.floor(blo[1] * scale - v0))
        x1, y1 = min(W, int(math.ceil(bhi[0] * scale - u0)) + 1), min(H, int(math.ceil(bhi[1] * scale - v0)) + 1)
        x0, y0 = max(0, x0), max(0, y0)
        uu, vv = np.meshgrid(((np.arange(x0, x1) + u0) / scale).astype(np.float32),
                             ((np.arange(y0, y1) + v0) / scale).astype(np.float32))
        d = uv_to_rays(uu, vv, projection)
        cam = d @ r.T.astype(np.float32)
        z = cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            mx = (f * cam[..., 0] / z + c[0]).astype(np.float32)
            my = (f * cam[..., 1] / z + c[1]).astype(np.float32)
        h, w = img.shape[:2]
        ok = (z > 1e-6) & (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        mx[~ok], my[~ok] = -10, -10
        tile = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        canvas = np.zeros((H, W, 3), np.uint8)
        mask = np.zeros((H, W), np.uint8)
        canvas[y0:y1, x0:x1] = tile
        mask[y0:y1, x0:x1] = ok.astype(np.uint8) * 255
        layers.append((canvas, mask))
    return layers, scale, (u0, v0)


def fast_crop(valid: np.ndarray, max_side: int = 1200, inset: int = 2) -> CropRect:
    """最大内接矩形：先把掩码缩小（只保留全有效的块），再调用基础示例的算法，最后放大回来。"""

    h, w = valid.shape
    k = max(1, math.ceil(max(h, w) / max_side))
    small = cv2.resize(valid.astype(np.uint8) * 255, (w // k, h // k), interpolation=cv2.INTER_AREA) == 255
    r = _largest_rectangle(small)
    return CropRect(r.x * k + inset, r.y * k + inset, r.width * k - 2 * inset, r.height * k - 2 * inset)


# ---------------------------------------------------------------- 主流程

def stitch_wide(
    images: Sequence[np.ndarray],
    paths: Sequence[str | Path] | None = None,
    *,
    projection: str = "cylindrical",
    options: StitchOptions | None = None,
    max_megapixels: float = 12,
    focal_px: float | None = None,
    features: Sequence[FeatureSet] | None = None,
    pairs: list[PairEvidence] | None = None,
    use_ba: bool = True,
    use_wave: bool = True,
) -> WideResult:
    """images 为按拍摄顺序排列的 RGB 原图。"""

    if projection not in PROJECTIONS:
        raise ValueError(projection)
    opts = options or StitchOptions()
    n = len(images)
    anchor = n // 2
    centers = [np.array([(im.shape[1] - 1) / 2, (im.shape[0] - 1) / 2]) for im in images]
    if features is None:
        features = [extract_features(im, options=opts) for im in images]
    if pairs is None:
        pairs = match_adjacent(features, opts)

    # 焦距：EXIF 等效焦距优先，没有时用相邻单应估计的中位数
    info: dict = {}
    fh = [focal_from_homography(p.H, centers[p.index], centers[p.index + 1]) for p in pairs]
    fh = [v for v in fh if v]
    info["focal_homography_each"] = fh
    info["focal_homography"] = float(np.median(fh)) if fh else None
    exif_f = None
    if paths is not None:
        vals = [exif_info(p, im.shape[:2]).get("focal_px") for p, im in zip(paths, images)]
        vals = [v for v in vals if v]
        exif_f = float(np.median(vals)) if vals else None
    info["focal_exif"] = exif_f
    f0 = focal_px or exif_f or info["focal_homography"] or 1.2 * max(images[0].shape[:2])
    info["focal_init"] = f0
    info["focal_source"] = "指定" if focal_px else ("EXIF" if exif_f else ("单应" if fh else "默认"))

    R = initial_rotations(pairs, f0, centers, n, anchor)
    f = f0
    if use_ba:
        R, f, ba = bundle_adjust(pairs, R, f0, centers, anchor)
        info.update(ba)
    info["focal_ba"] = f
    if use_wave:
        R = wave_correct(R)

    # 各图光轴的水平转角，用来报告总视角
    yaws = [math.degrees(math.atan2(r[2, 0], r[2, 2])) for r in R]
    info["yaw_deg"] = yaws
    h, w = images[0].shape[:2]
    info["hfov_single_deg"] = math.degrees(2 * math.atan(w / 2 / f))
    info["hfov_total_deg"] = max(yaws) - min(yaws) + info["hfov_single_deg"]

    layers, scale, offset = render(images, R, f, centers, projection, max_megapixels, opts)
    blended = blend_panorama([l[0] for l in layers], [l[1] for l in layers], options=opts)
    crop = fast_crop(blended.valid_mask)
    info["exposure_gains"] = list(blended.exposure_gains)
    return WideResult(
        image=np.ascontiguousarray(crop.apply(blended.image)), full=blended.image,
        valid=blended.valid_mask, crop=crop, layers=tuple(layers), rotations=R, focal=f,
        centers=centers, scale=scale, offset=offset, projection=projection, pairs=pairs, info=info,
    )


def to_canvas(result: WideResult, i: int, pts: np.ndarray) -> np.ndarray:
    """把第 i 张原图上的点映射到 result 的画布坐标。"""

    uv = image_to_uv(pts, result.rotations[i], result.focal, result.centers[i], result.projection)
    return uv * result.scale - np.array(result.offset)
