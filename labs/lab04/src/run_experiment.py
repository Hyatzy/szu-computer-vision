"""
[INPUT]: depends on mobile_sam (SamPredictor, sam_model_registry), torch, cv2, numpy, matplotlib;
         reads data/traffic_clip.mp4 and MobileSAM/weights/mobile_sam.pt
[OUTPUT]: generates single-frame point-vs-box comparison, full-sequence box-prompt tracking video & CSV,
          expand-ratio ablation comparison, optical-flow hybrid tracking benchmark, and report figures under outputs/
[POS]: main reproducible experiment script for CV Assignment 4 (MobileSAM Reproduction and Application)
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""

import csv
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "MobileSAM") not in sys.path:
    sys.path.insert(0, str(ROOT / "MobileSAM"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mobile_sam import SamPredictor, sam_model_registry

warnings.filterwarnings("ignore")

# 配置中文字体（macOS 优先 PingFang SC / Hiragino Sans GB / Heiti TC）
plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Songti SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

VIDEO_PATH = ROOT / "data" / "traffic_clip.mp4"
WEIGHTS_PATH = ROOT / "MobileSAM" / "weights" / "mobile_sam.pt"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 实验固定参数
STRIDE = 5  # 等间隔抽帧步长（141帧 -> 29帧，帧号 0, 5, ..., 140）
INIT_POINT = np.array([[483, 279]], dtype=np.float32)
INIT_LABEL = np.array([1], dtype=np.int32)
INIT_BOX = np.array([466, 267, 501, 291], dtype=np.float32)  # [x1, y1, x2, y2]
LINE_Y = 400  # 终点线纵坐标（1280x720 画面中）
CHECK_FRAME_IDS = [25, 50, 75, 100, 125]  # 排除首帧后预先等间隔选取的 5 个核对帧


def get_device_name() -> str:
    try:
        brand = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if brand:
            return brand
    except Exception:
        pass
    return platform.processor() or platform.machine()


def load_sampled_frames(video_path: Path, stride: int = STRIDE):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    idx = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frames.append((idx, frame_bgr))
        idx += 1
    cap.release()
    return frames, fps, idx


def build_predictor(device: str = "cpu") -> SamPredictor:
    mobile_sam = sam_model_registry["vit_t"](checkpoint=str(WEIGHTS_PATH))
    mobile_sam.to(device=device)
    mobile_sam.eval()
    return SamPredictor(mobile_sam)


def mask_stats(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    return {
        "area": int(len(xs)),
        "centroid": (cx, cy),
        "bbox": [x1, y1, x2, y2],
    }


def expand_box(bbox, expand_ratio: float, img_w: int, img_h: int):
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    dx = w * expand_ratio
    dy = h * expand_ratio
    nx1 = max(0, int(round(x1 - dx)))
    ny1 = max(0, int(round(y1 - dy)))
    nx2 = min(img_w - 1, int(round(x2 + dx)))
    ny2 = min(img_h - 1, int(round(y2 + dy)))
    return np.array([nx1, ny1, nx2, ny2], dtype=np.float32)


def overlay_mask_rgb(rgb: np.ndarray, mask: np.ndarray, color=(30, 144, 255), alpha=0.5):
    vis = rgb.copy().astype(np.float32)
    c = np.array(color, dtype=np.float32)
    vis[mask] = vis[mask] * (1 - alpha) + c * alpha
    # 绘制轮廓线
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    vis_u8 = vis.astype(np.uint8)
    cv2.drawContours(vis_u8, contours, -1, color, 2)
    return vis_u8


def run_single_frame_comparison(predictor: SamPredictor, frame_bgr: np.ndarray):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    t0 = time.perf_counter()
    predictor.set_image(rgb)
    t_enc = time.perf_counter() - t0

    # 点提示
    t1 = time.perf_counter()
    masks_pt, scores_pt, _ = predictor.predict(
        point_coords=INIT_POINT,
        point_labels=INIT_LABEL,
        multimask_output=True,
    )
    t_pt = time.perf_counter() - t1
    best_pt = int(np.argmax(scores_pt))
    mask_pt = masks_pt[best_pt]
    score_pt = float(scores_pt[best_pt])
    st_pt = mask_stats(mask_pt)

    # 框提示
    t2 = time.perf_counter()
    masks_bx, scores_bx, _ = predictor.predict(
        box=INIT_BOX[None, :],
        multimask_output=True,
    )
    t_bx = time.perf_counter() - t2
    best_bx = int(np.argmax(scores_bx))
    mask_bx = masks_bx[best_bx]
    score_bx = float(scores_bx[best_bx])
    st_bx = mask_stats(mask_bx)

    # 绘图：上排全图并排，下排局部放大并排
    vis_pt = overlay_mask_rgb(rgb, mask_pt, color=(255, 80, 80), alpha=0.55)
    vis_bx = overlay_mask_rgb(rgb, mask_bx, color=(30, 180, 90), alpha=0.55)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=200)
    # 左上：点提示全图
    axes[0, 0].imshow(vis_pt)
    axes[0, 0].scatter(
        INIT_POINT[:, 0], INIT_POINT[:, 1], c="yellow", edgecolors="black", s=90, marker="*", zorder=5
    )
    axes[0, 0].set_title(
        f"前景点提示 (483, 279) | 得分={score_pt:.4f} | 面积={st_pt['area']} px",
        fontsize=11,
    )
    axes[0, 0].axis("off")

    # 右上：框提示全图
    axes[0, 1].imshow(vis_bx)
    x1, y1, x2, y2 = INIT_BOX
    rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="yellow", linewidth=2)
    axes[0, 1].add_patch(rect)
    axes[0, 1].set_title(
        f"矩形框提示 [466, 267, 501, 291] | 得分={score_bx:.4f} | 面积={st_bx['area']} px",
        fontsize=11,
    )
    axes[0, 1].axis("off")

    # 局部放大范围
    cx1, cy1, cx2, cy2 = 420, 235, 545, 325
    axes[1, 0].imshow(vis_pt[cy1:cy2, cx1:cx2])
    axes[1, 0].scatter(
        INIT_POINT[:, 0] - cx1, INIT_POINT[:, 1] - cy1, c="yellow", edgecolors="black", s=160, marker="*", zorder=5
    )
    axes[1, 0].set_title("点提示局部放大（检查掩膜边界）", fontsize=11)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(vis_bx[cy1:cy2, cx1:cx2])
    rect2 = plt.Rectangle(
        (x1 - cx1, y1 - cy1), x2 - x1, y2 - y1, fill=False, edgecolor="yellow", linewidth=2.2
    )
    axes[1, 1].add_patch(rect2)
    axes[1, 1].set_title("框提示局部放大（检查掩膜边界）", fontsize=11)
    axes[1, 1].axis("off")

    plt.tight_layout()
    fig_path = OUT_DIR / "fig1_point_vs_box.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "encode_ms": t_enc * 1000,
        "point": {
            "coords": INIT_POINT.tolist(),
            "score": score_pt,
            "all_scores": [float(s) for s in scores_pt],
            "area": st_pt["area"],
            "bbox": st_pt["bbox"],
            "centroid": st_pt["centroid"],
            "predict_ms": t_pt * 1000,
        },
        "box": {
            "coords": INIT_BOX.tolist(),
            "score": score_bx,
            "all_scores": [float(s) for s in scores_bx],
            "area": st_bx["area"],
            "bbox": st_bx["bbox"],
            "centroid": st_bx["centroid"],
            "predict_ms": t_bx * 1000,
        },
        "figure": str(fig_path),
    }


def run_box_tracking(
    predictor: SamPredictor,
    sampled_frames,
    expand_ratio: float = 0.25,
    save_video_path: Path = None,
    save_check_dir: Path = None,
):
    """基于上一帧掩膜外接框扩展的逐帧 MobileSAM 跟踪与车辆越线状态识别。"""
    h, w = sampled_frames[0][1].shape[:2]
    current_box = INIT_BOX.copy()
    prev_centroid = None
    trajectory = []
    records = []
    masks_by_fid = {}
    boxes_by_fid = {}

    writer = None
    if save_video_path is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        # 抽帧视频以 5 fps 播放（原视频 25fps / stride 5 = 5fps，保持原速）
        writer = cv2.VideoWriter(str(save_video_path), fourcc, 5.0, (w, h))

    if save_check_dir is not None:
        save_check_dir.mkdir(parents=True, exist_ok=True)

    first_cross_fid = None
    lost = False

    for step_idx, (fid, frame_bgr) in enumerate(sampled_frames):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        predictor.set_image(rgb)
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        if not lost:
            masks, scores, _ = predictor.predict(
                box=current_box[None, :],
                multimask_output=True,
            )
            best_idx = int(np.argmax(scores))
            mask = masks[best_idx]
            score = float(scores[best_idx])
        else:
            mask = np.zeros((h, w), dtype=bool)
            score = 0.0
        t_pred = time.perf_counter() - t1
        total_ms = (t_enc + t_pred) * 1000.0

        st = mask_stats(mask)
        is_lost_now = False
        if lost or st is None or st["area"] < 50 or score < 0.50:
            is_lost_now = True
        elif prev_centroid is not None:
            dist = np.hypot(
                st["centroid"][0] - prev_centroid[0],
                st["centroid"][1] - prev_centroid[1],
            )
            if dist > 200:
                is_lost_now = True

        if is_lost_now:
            lost = True
            state_str = "丢失"
            cx, cy = -1.0, -1.0
            area = 0
            bbox = [0, 0, 0, 0]
        else:
            cx, cy = st["centroid"]
            area = st["area"]
            bbox = st["bbox"]
            state_str = "越线后" if cy >= LINE_Y else "越线前"
            if state_str == "越线后" and first_cross_fid is None:
                first_cross_fid = fid
            trajectory.append((int(round(cx)), int(round(cy))))
            prev_centroid = (cx, cy)

        used_prompt_box = [int(round(v)) for v in current_box.tolist()]
        masks_by_fid[fid] = mask.copy()
        boxes_by_fid[fid] = used_prompt_box

        # 更新下一帧的提示框
        if not lost:
            current_box = expand_box(bbox, expand_ratio, w, h)

        rec = {
            "sample_idx": step_idx,
            "frame_id": fid,
            "time_s": round(fid / 25.0, 2),
            "score": round(score, 4),
            "area": area,
            "cx": round(cx, 1),
            "cy": round(cy, 1),
            "state": state_str,
            "prompt_box": used_prompt_box,
            "mask_bbox": bbox,
            "encode_ms": round(t_enc * 1000.0, 2),
            "predict_ms": round(t_pred * 1000.0, 2),
            "total_ms": round(total_ms, 2),
        }
        records.append(rec)

        # 绘制可视化帧
        vis_rgb = overlay_mask_rgb(rgb, mask, color=(30, 180, 90), alpha=0.50) if not lost else rgb.copy()
        vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)

        # 绘制终点线
        cv2.line(vis_bgr, (0, LINE_Y), (w, LINE_Y), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(
            vis_bgr,
            f"FINISH LINE (y={LINE_Y})",
            (18, LINE_Y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        # 绘制提示框与质心轨迹
        px1, py1, px2, py2 = used_prompt_box
        cv2.rectangle(vis_bgr, (px1, py1), (px2, py2), (0, 255, 255), 2)
        for i in range(1, len(trajectory)):
            cv2.line(vis_bgr, trajectory[i - 1], trajectory[i], (255, 200, 0), 3, cv2.LINE_AA)
        if not lost:
            cv2.circle(vis_bgr, (int(round(cx)), int(round(cy))), 5, (0, 0, 255), -1)

        # 顶部信息栏
        cv2.rectangle(vis_bgr, (12, 12), (610, 88), (20, 20, 20), -1)
        state_en = {"越线前": "BEFORE LINE", "越线后": "AFTER LINE", "丢失": "LOST"}[state_str]
        status_color = (0, 220, 255) if state_str == "越线前" else ((0, 255, 100) if state_str == "越线后" else (0, 0, 255))
        cv2.putText(
            vis_bgr,
            f"Frame #{fid:03d} ({fid/25.0:.2f}s) | State: {state_en}",
            (24, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            status_color,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            vis_bgr,
            f"Centroid: ({cx:.1f}, {cy:.1f}) | Score: {score:.3f} | Expand: {expand_ratio:.2f}",
            (24, 76),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        if writer is not None:
            writer.write(vis_bgr)

        if save_check_dir is not None and fid in CHECK_FRAME_IDS:
            cv2.imwrite(str(save_check_dir / f"raw_f{fid:03d}.jpg"), frame_bgr)
            cv2.imwrite(str(save_check_dir / f"pred_f{fid:03d}.jpg"), vis_bgr)

    if writer is not None:
        writer.release()

    avg_total_ms = float(np.mean([r["total_ms"] for r in records]))
    avg_enc_ms = float(np.mean([r["encode_ms"] for r in records]))
    avg_pred_ms = float(np.mean([r["predict_ms"] for r in records]))
    return {
        "expand_ratio": expand_ratio,
        "first_cross_fid": first_cross_fid,
        "avg_encode_ms": round(avg_enc_ms, 2),
        "avg_predict_ms": round(avg_pred_ms, 2),
        "avg_total_ms": round(avg_total_ms, 2),
        "lost_frames": sum(1 for r in records if r["state"] == "丢失"),
        "records": records,
        "masks_by_fid": masks_by_fid,
        "boxes_by_fid": boxes_by_fid,
    }


def run_optical_flow_hybrid(
    predictor: SamPredictor,
    sampled_frames,
    keyframe_interval: int = 4,
    expand_ratio: float = 0.25,
    save_video_path: Path = None,
):
    """选做：仅在关键帧运行 MobileSAM，其余帧用 Lucas-Kanade 稀疏光流平移掩膜与更新质心。"""
    h, w = sampled_frames[0][1].shape[:2]
    current_box = INIT_BOX.copy()
    prev_gray = None
    prev_mask = None
    trajectory = []
    records = []
    first_cross_fid = None

    writer = None
    if save_video_path is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_video_path), fourcc, 5.0, (w, h))

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    for step_idx, (fid, frame_bgr) in enumerate(sampled_frames):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        is_keyframe = (step_idx % keyframe_interval == 0)

        t0 = time.perf_counter()
        if is_keyframe or prev_mask is None:
            predictor.set_image(rgb)
            masks, scores, _ = predictor.predict(
                box=current_box[None, :],
                multimask_output=True,
            )
            best_idx = int(np.argmax(scores))
            mask = masks[best_idx]
            score = float(scores[best_idx])
            method = "MobileSAM"
        else:
            # 在上一帧掩膜区域内提取角点，用 LK 光流估计目标平移量
            mask_u8 = (prev_mask.astype(np.uint8) * 255)
            pts = cv2.goodFeaturesToTrack(
                prev_gray,
                mask=mask_u8,
                maxCorners=60,
                qualityLevel=0.05,
                minDistance=4,
                blockSize=5,
            )
            dx, dy = 0.0, 0.0
            if pts is not None and len(pts) >= 3:
                next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray, pts, None, **lk_params
                )
                good_old = pts[status.flatten() == 1]
                good_new = next_pts[status.flatten() == 1]
                if len(good_old) >= 3:
                    shifts = good_new - good_old
                    dx = float(np.median(shifts[:, 0, 0]))
                    dy = float(np.median(shifts[:, 0, 1]))
            # 按估计位移平移上一帧掩膜
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv2.warpAffine(
                prev_mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST
            )
            mask = shifted > 0
            score = -1.0  # 光流帧无 SAM 得分
            method = "OpticalFlow"

        total_ms = (time.perf_counter() - t0) * 1000.0
        st = mask_stats(mask)
        if st is None or st["area"] < 30:
            state_str = "丢失"
            cx, cy = -1.0, -1.0
            area = 0
            bbox = [0, 0, 0, 0]
        else:
            cx, cy = st["centroid"]
            area = st["area"]
            bbox = st["bbox"]
            state_str = "越线后" if cy >= LINE_Y else "越线前"
            if state_str == "越线后" and first_cross_fid is None:
                first_cross_fid = fid
            trajectory.append((int(round(cx)), int(round(cy))))
            current_box = expand_box(bbox, expand_ratio, w, h)

        prev_gray = gray
        prev_mask = mask

        records.append(
            {
                "sample_idx": step_idx,
                "frame_id": fid,
                "method": method,
                "cx": round(cx, 1),
                "cy": round(cy, 1),
                "area": area,
                "state": state_str,
                "total_ms": round(total_ms, 2),
            }
        )

        if writer is not None:
            color = (30, 180, 90) if method == "MobileSAM" else (255, 140, 0)
            vis_rgb = overlay_mask_rgb(rgb, mask, color=color, alpha=0.50)
            vis_bgr = cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR)
            cv2.line(vis_bgr, (0, LINE_Y), (w, LINE_Y), (0, 0, 255), 2, cv2.LINE_AA)
            for i in range(1, len(trajectory)):
                cv2.line(vis_bgr, trajectory[i - 1], trajectory[i], (255, 200, 0), 3, cv2.LINE_AA)
            if state_str != "丢失":
                cv2.circle(vis_bgr, (int(round(cx)), int(round(cy))), 5, (0, 0, 255), -1)
            cv2.rectangle(vis_bgr, (12, 12), (640, 84), (20, 20, 20), -1)
            state_en = {"越线前": "BEFORE LINE", "越线后": "AFTER LINE", "丢失": "LOST"}[state_str]
            cv2.putText(
                vis_bgr,
                f"Frame #{fid:03d} | {method} | State: {state_en}",
                (24, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 200) if method == "MobileSAM" else (0, 180, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis_bgr,
                f"Centroid: ({cx:.1f}, {cy:.1f}) | Time: {total_ms:.1f} ms",
                (24, 74),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            writer.write(vis_bgr)

    if writer is not None:
        writer.release()

    avg_total_ms = float(np.mean([r["total_ms"] for r in records]))
    sam_ms = float(np.mean([r["total_ms"] for r in records if r["method"] == "MobileSAM"]))
    flow_ms = float(np.mean([r["total_ms"] for r in records if r["method"] == "OpticalFlow"]))
    return {
        "keyframe_interval": keyframe_interval,
        "first_cross_fid": first_cross_fid,
        "avg_total_ms": round(avg_total_ms, 2),
        "avg_sam_ms": round(sam_ms, 2),
        "avg_flow_ms": round(flow_ms, 2),
        "records": records,
    }


def make_sequence_figure(sampled_frames, base_res):
    """生成 6 帧连续轨迹与越线状态展示图。"""
    pick_fids = [0, 30, 60, 80, 110, 140]
    frame_map = {fid: bgr for fid, bgr in sampled_frames}
    rec_map = {r["frame_id"]: r for r in base_res["records"]}

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6), dpi=200)
    for ax, fid in zip(axes.flat, pick_fids):
        rgb = cv2.cvtColor(frame_map[fid], cv2.COLOR_BGR2RGB)
        mask = base_res["masks_by_fid"][fid]
        rec = rec_map[fid]
        vis = overlay_mask_rgb(rgb, mask, color=(30, 180, 90), alpha=0.52)
        ax.imshow(vis)
        ax.axhline(LINE_Y, color="red", linestyle="--", linewidth=1.6)
        # 画出截止当前帧的历史轨迹
        pts = [
            (r["cx"], r["cy"])
            for r in base_res["records"]
            if r["frame_id"] <= fid and r["state"] != "丢失"
        ]
        if len(pts) >= 2:
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color="deepskyblue", linewidth=2.2)
        if rec["state"] != "丢失":
            ax.scatter([rec["cx"]], [rec["cy"]], color="yellow", edgecolors="red", s=45, zorder=5)
        ax.set_title(
            f"第 {fid} 帧 ({rec['time_s']:.2f}s) | {rec['state']} | y={rec['cy']:.1f}",
            fontsize=10.5,
        )
        ax.axis("off")

    plt.tight_layout()
    out_path = OUT_DIR / "fig2_tracking_sequence.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def make_ablation_figure(sampled_frames, res_a, res_b, target_fid: int):
    """并排展示同一帧在不同扩展比例下的掩膜与提示框对比。"""
    frame_map = {fid: bgr for fid, bgr in sampled_frames}
    rgb = cv2.cvtColor(frame_map[target_fid], cv2.COLOR_BGR2RGB)

    rec_a = {r["frame_id"]: r for r in res_a["records"]}[target_fid]
    rec_b = {r["frame_id"]: r for r in res_b["records"]}[target_fid]
    mask_a = res_a["masks_by_fid"][target_fid]
    mask_b = res_b["masks_by_fid"][target_fid]
    box_a = res_a["boxes_by_fid"][target_fid]
    box_b = res_b["boxes_by_fid"][target_fid]

    vis_a = overlay_mask_rgb(rgb, mask_a, color=(255, 80, 80), alpha=0.55) if rec_a["state"] != "丢失" else rgb.copy()
    vis_b = overlay_mask_rgb(rgb, mask_b, color=(30, 180, 90), alpha=0.55) if rec_b["state"] != "丢失" else rgb.copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
    for ax, vis, box, rec, ratio in [
        (axes[0], vis_a, box_a, rec_a, res_a["expand_ratio"]),
        (axes[1], vis_b, box_b, rec_b, res_b["expand_ratio"]),
    ]:
        ax.imshow(vis)
        ax.axhline(LINE_Y, color="red", linestyle="--", linewidth=1.4)
        x1, y1, x2, y2 = box
        ax.add_patch(
            plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="yellow", linewidth=2)
        )
        ax.set_title(
            f"第 {target_fid} 帧 | expand={ratio:.2f} | 状态={rec['state']} | 面积={rec['area']} px | 得分={rec['score']:.3f}",
            fontsize=10.5,
        )
        ax.axis("off")

    plt.tight_layout()
    out_path = OUT_DIR / "fig3_ablation_expand.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def make_optical_flow_figure(base_res, flow_res):
    """对比逐帧 MobileSAM 与关键帧 MobileSAM + 光流的质心 y 轨迹和单帧耗时。"""
    fids = [r["frame_id"] for r in base_res["records"]]
    y_sam = [r["cy"] for r in base_res["records"]]
    y_flow = [r["cy"] for r in flow_res["records"]]
    t_sam = [r["total_ms"] for r in base_res["records"]]
    t_flow = [r["total_ms"] for r in flow_res["records"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), dpi=200)

    ax1.plot(fids, y_sam, "o-", color="#1f77b4", linewidth=2, markersize=4.5, label="逐帧 MobileSAM")
    ax1.plot(fids, y_flow, "s--", color="#ff7f0e", linewidth=1.8, markersize=4.0, label="关键帧 MobileSAM + LK 光流 (K=4)")
    ax1.axhline(LINE_Y, color="red", linestyle=":", linewidth=1.6, label=f"终点线 (y={LINE_Y})")
    ax1.set_xlabel("原视频帧号", fontsize=10.5)
    ax1.set_ylabel("目标掩膜质心纵坐标 cy (px)", fontsize=10.5)
    ax1.set_title("车辆质心纵向轨迹对比", fontsize=11.5)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.bar(
        np.array(fids) - 0.9,
        t_sam,
        width=1.8,
        color="#1f77b4",
        alpha=0.8,
        label=f"逐帧 MobileSAM (均值 {base_res['avg_total_ms']:.1f} ms)",
    )
    ax2.bar(
        np.array(fids) + 0.9,
        t_flow,
        width=1.8,
        color="#ff7f0e",
        alpha=0.85,
        label=f"关键帧+光流 (均值 {flow_res['avg_total_ms']:.1f} ms)",
    )
    ax2.set_xlabel("原视频帧号", fontsize=10.5)
    ax2.set_ylabel("单帧处理耗时 (ms)", fontsize=10.5)
    ax2.set_title("逐帧耗时对比（含图像编码与掩膜预测）", fontsize=11.5)
    ax2.legend(fontsize=9)
    ax2.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = OUT_DIR / "fig4_optical_flow_compare.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def main():
    device_name = get_device_name()
    # 默认使用 CPU 以保证跨设备确定性与完全符合“可用 CPU，无需训练”的作业说明
    device = "cpu"
    print(f"Device: {device_name} | Inference backend: {device}")

    sampled_frames, fps, total_raw_frames = load_sampled_frames(VIDEO_PATH, STRIDE)
    print(
        f"Loaded {len(sampled_frames)} sampled frames from {total_raw_frames} raw frames "
        f"(fps={fps:.1f}, stride={STRIDE})"
    )

    predictor = build_predictor(device=device)

    # 1. 单帧点提示 vs 框提示对比
    print("Running Step 1: Single-frame point vs box prompt comparison...")
    single_res = run_single_frame_comparison(predictor, sampled_frames[0][1])
    print(
        f"  Point score={single_res['point']['score']:.4f}, area={single_res['point']['area']} | "
        f"Box score={single_res['box']['score']:.4f}, area={single_res['box']['area']}"
    )

    # 2. 主跟踪实验 (expand_ratio = 0.25)
    print("Running Step 2: Full-sequence box tracking (expand_ratio=0.25)...")
    base_res = run_box_tracking(
        predictor,
        sampled_frames,
        expand_ratio=0.25,
        save_video_path=OUT_DIR / "tracking_result.mp4",
        save_check_dir=OUT_DIR / "check_frames",
    )
    print(
        f"  First cross frame: {base_res['first_cross_fid']} | "
        f"Avg time: {base_res['avg_total_ms']} ms/frame "
        f"(enc {base_res['avg_encode_ms']} + pred {base_res['avg_predict_ms']}) | "
        f"Lost: {base_res['lost_frames']}"
    )

    # 保存逐帧 CSV
    csv_path = OUT_DIR / "tracking_log.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_idx",
                "frame_id",
                "time_s",
                "score",
                "area",
                "cx",
                "cy",
                "state",
                "prompt_box",
                "mask_bbox",
                "encode_ms",
                "predict_ms",
                "total_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(base_res["records"])

    fig2_path = make_sequence_figure(sampled_frames, base_res)

    # 3. 对照实验：只改变提示框扩展比例（测试 0.00, 0.05, 0.25, 0.60）
    print("Running Step 3: Ablation on expand_ratio (0.00, 0.05, 0.60)...")
    ablation_results = {"0.25": base_res}
    for r in [0.00, 0.05, 0.60]:
        res_r = run_box_tracking(predictor, sampled_frames, expand_ratio=r)
        ablation_results[f"{r:.2f}"] = res_r
        print(
            f"  expand={r:.2f} -> first_cross={res_r['first_cross_fid']}, "
            f"avg_ms={res_r['avg_total_ms']}, lost={res_r['lost_frames']}"
        )

    # 选择对比最明显的帧（例如 expand=0.00 vs 0.25 在第 130 帧或第 135 帧）
    # 自动寻找两者面积或质心差异最显著的帧
    best_diff_fid = 130
    best_diff_val = -1.0
    r0_map = {r["frame_id"]: r for r in ablation_results["0.00"]["records"]}
    r25_map = {r["frame_id"]: r for r in base_res["records"]}
    for fid in r0_map:
        if fid == 0:
            continue
        a0, a25 = r0_map[fid]["area"], r25_map[fid]["area"]
        d = abs(a25 - a0) / max(1, a25)
        if r0_map[fid]["state"] == "丢失":
            d += 2.0
        if d > best_diff_val:
            best_diff_val = d
            best_diff_fid = fid
    fig3_path = make_ablation_figure(
        sampled_frames, ablation_results["0.00"], base_res, target_fid=best_diff_fid
    )
    print(f"  Ablation comparison figure generated at frame #{best_diff_fid} -> {fig3_path}")

    # 4. 选做：关键帧 MobileSAM + 光流跟踪
    print("Running Step 4 (Bonus): Keyframe MobileSAM + LK Optical Flow (K=4)...")
    flow_res = run_optical_flow_hybrid(
        predictor,
        sampled_frames,
        keyframe_interval=4,
        expand_ratio=0.25,
        save_video_path=OUT_DIR / "tracking_optical_flow.mp4",
    )
    # 计算两种方法的质心轨迹 RMSE
    errs = []
    state_match = 0
    for r_s, r_f in zip(base_res["records"], flow_res["records"]):
        if r_s["state"] == r_f["state"]:
            state_match += 1
        if r_s["state"] != "丢失" and r_f["state"] != "丢失":
            errs.append(np.hypot(r_s["cx"] - r_f["cx"], r_s["cy"] - r_f["cy"]))
    rmse_px = float(np.sqrt(np.mean(np.square(errs)))) if errs else -1.0
    speedup = base_res["avg_total_ms"] / max(1e-6, flow_res["avg_total_ms"])
    fig4_path = make_optical_flow_figure(base_res, flow_res)
    print(
        f"  Flow hybrid: first_cross={flow_res['first_cross_fid']}, "
        f"avg_ms={flow_res['avg_total_ms']} (SAM {flow_res['avg_sam_ms']} / Flow {flow_res['avg_flow_ms']}), "
        f"speedup={speedup:.2f}x, centroid_RMSE={rmse_px:.2f}px, state_match={state_match}/{len(sampled_frames)}"
    )

    # 汇总 JSON 供核对与报告自动引用
    summary = {
        "device_name": device_name,
        "inference_backend": device,
        "video": {
            "path": str(VIDEO_PATH),
            "source_url": "https://media.roboflow.com/supervision/video-examples/vehicles.mp4",
            "clip_range_raw_frames": [110, 250],
            "resolution": [1280, 720],
            "fps": fps,
            "total_frames": total_raw_frames,
            "duration_s": round(total_raw_frames / fps, 2),
            "stride": STRIDE,
            "sampled_count": len(sampled_frames),
            "line_y": LINE_Y,
        },
        "single_frame": single_res,
        "main_tracking": {
            k: v
            for k, v in base_res.items()
            if k not in ("masks_by_fid", "boxes_by_fid")
        },
        "ablation": {
            ratio: {
                "expand_ratio": res["expand_ratio"],
                "first_cross_fid": res["first_cross_fid"],
                "avg_encode_ms": res["avg_encode_ms"],
                "avg_predict_ms": res["avg_predict_ms"],
                "avg_total_ms": res["avg_total_ms"],
                "lost_frames": res["lost_frames"],
                "check_frame_states": {
                    str(fid): next(r for r in res["records"] if r["frame_id"] == fid)
                    for fid in CHECK_FRAME_IDS
                },
            }
            for ratio, res in ablation_results.items()
        },
        "ablation_highlight_fid": best_diff_fid,
        "optical_flow_bonus": {
            "keyframe_interval": flow_res["keyframe_interval"],
            "first_cross_fid": flow_res["first_cross_fid"],
            "avg_total_ms": flow_res["avg_total_ms"],
            "avg_sam_ms": flow_res["avg_sam_ms"],
            "avg_flow_ms": flow_res["avg_flow_ms"],
            "speedup": round(speedup, 2),
            "centroid_rmse_px": round(rmse_px, 2),
            "state_match": f"{state_match}/{len(sampled_frames)}",
        },
        "figures": {
            "fig1_point_vs_box": single_res["figure"],
            "fig2_tracking_sequence": fig2_path,
            "fig3_ablation_expand": fig3_path,
            "fig4_optical_flow_compare": fig4_path,
        },
    }
    summary_path = OUT_DIR / "experiment_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"All done! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
