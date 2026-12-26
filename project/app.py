"""
[INPUT]: 依赖 gradio、matplotlib、OpenCV；models/multinex、models/detector、methods/lam、analysis/prior_extractor；
         experiments/exdark（读 ExDark 图与真值框）、experiments/det_metrics（单图 TP/FP 匹配）、experiments/detect_eval（子集名单）；
         outputs/metrics.json 与 outputs/<实验>/<版本>/、outputs/stats/<版本>/、outputs/figures/<版本>/
[OUTPUT]: 本地 Web 界面：python app.py（默认 http://127.0.0.1:7860）；页面函数 page_enhance、page_detect、pick_exdark、
          page_analysis、export_results、page_video 可直接调用
[POS]: 课程项目的展示层，对应开题第 12 节四页。图像增强（含权重图与先验图）；目标检测前后对比，从 ExDark 测试子集选图时
       叠加真值框并算单图 TP/FP/FN/P/R（口径同 det_metrics.evaluate，只作演示）；实验分析（只读结果，按版本过滤，默认
       params.yaml 的 official_tag，可把该版本结果打成 zip 导出到系统临时目录，不写 outputs）；视频（逐帧 Multinex + LAM，
       输出原视频与 LAM 并排的 mp4，无时序算法）。根目录有 deploy_profile.yaml 时（魔搭部署包）读取其中的监听地址、
       端口与视频页上限
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import json
import shutil
import tempfile
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analysis.prior_extractor import PriorProbe  # noqa: E402
from experiments.common import DATA, OUT, ROOT, Timer, to_numpy, to_tensor  # noqa: E402
from experiments.det_metrics import _match  # noqa: E402
from experiments.detect_eval import SUBSETS  # noqa: E402
from experiments.exdark import load_boxes, load_image  # noqa: E402
from methods.lam import lam_fuse  # noqa: E402
from models.detector import EXDARK_CLASSES, Detector  # noqa: E402
from models.multinex import CHECKPOINTS, enhance, load_multinex, pick_device  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
# 部署配置（可选）：线上部署包根目录放 deploy_profile.yaml，覆盖监听地址与视频页上限；本机没有该文件，用默认值
_PROFILE_PATH = ROOT / "deploy_profile.yaml"
PROFILE = yaml.safe_load(_PROFILE_PATH.read_text(encoding="utf-8")) if _PROFILE_PATH.exists() else {}
DEV = pick_device()
MAX_SIDE = 1280      # 图片长边上限，与 detect_eval --max-side 默认值相同
IOU_EVAL = 0.5       # 单图评估的 IoU 阈值，与 detect_eval 相同
VIDEO_MAX_FRAMES = PROFILE.get("video_max_frames", 300)
VIDEO_MAX_SIDE = PROFILE.get("video_max_side", 640)


def _ascii_tmp():
    """导出与视频的临时目录。cv2 视频读写不支持非 ASCII 路径：系统临时目录含中文时退到盘符根下的 nvx_tmp。"""
    base = Path(tempfile.gettempdir())
    return base if str(base).isascii() else Path(base.anchor) / "nvx_tmp"


TMP = _ascii_tmp()


@lru_cache(maxsize=4)
def get_net(ckpt):
    return load_multinex(ckpt, DEV)


@lru_cache(maxsize=1)
def get_det():
    d = CFG["detector"]
    # 显示阈值取 pr_conf：画出的框就是参与 P/R 统计的框
    det = Detector(d["weights"], d["imgsz"], d["pr_conf"], d["iou_nms"], device=DEV.type if DEV.type != "cuda" else 0)
    det(np.zeros((64, 64, 3), np.float32))  # 预热，避免首张图的计时含模型加载
    return det


def _prep(img_u8):
    img = img_u8.astype(np.float32) / 255.0
    if max(img.shape[:2]) > MAX_SIDE:
        s = MAX_SIDE / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def _u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def _heat(m, cmap="inferno"):
    return _u8(plt.get_cmap(cmap)(np.clip(m, 0, 1))[..., :3])


def _run(img, ckpt, tau_l, tau_h, sigma):
    """img：已归一化、已限长边的 float RGB。"""
    net = get_net(ckpt)
    x = to_tensor(img, DEV)
    # 计时带设备同步：GPU 异步执行，不同步会把网络耗时记到 LAM 融合头上
    with Timer(DEV) as t_net, PriorProbe(net) as probe:
        y = enhance(net, x)
    with Timer(DEV) as t_lam:
        fused, alpha, L = lam_fuse(x, y, tau_l, tau_h, sigma, "smooth")
    return img, y, fused, alpha, L, probe.priors, t_net.ms, t_lam.ms


# ============================================================
# 页面一：图像增强
# ============================================================
def page_enhance(img_u8, ckpt, tau_l, tau_h, sigma):
    if img_u8 is None:
        return None, None, None, None, None, [], ""
    if tau_h <= tau_l:
        raise gr.Error("需要 τh > τl")
    img, y, fused, alpha, L, priors, t_net, t_lam = _run(_prep(img_u8), ckpt, tau_l, tau_h, sigma)
    a = to_numpy(alpha)[..., 0]
    gallery = []
    for stack in ("illum", "chroma"):
        for name, p in priors[stack].items():
            m = to_numpy(p)[..., 0]
            lo, hi = np.percentile(m, 1), np.percentile(m, 99)
            gallery.append((_heat((m - lo) / max(hi - lo, 1e-6), "viridis"), f"{stack}:{name}"))
    info = (f"Multinex {t_net:.1f} ms，LAM 融合 {t_lam:.1f} ms（{DEV}）｜α 均值 {a.mean():.3f}，"
            f"α<1 的像素 {(a < 1).mean() * 100:.1f}%｜尺寸 {img.shape[1]}×{img.shape[0]}")
    return _u8(img), _u8(to_numpy(y)), _u8(to_numpy(fused)), _heat(a), _heat(to_numpy(L)[..., 0], "gray"), gallery, info


# ============================================================
# 页面二：目标检测（同一检测器，置信度 pr_conf）
#   上传的图拿不到文件名，没有标注；从 ExDark 测试子集选图时按 detect_eval 同一口径
#   （长边缩到 1280、框同比例缩放）载入图与真值框，检测后算单图 TP/FP/FN/P/R
# ============================================================
GT_COLOR, DET_COLOR = (255, 0, 255), (0, 255, 0)   # RGB：真值品红，检测绿
SUBSET_NAMES = {"main": "主子集", "mixed": "混合光照子集"}


def exdark_choices():
    """下拉框选项 [(显示名, 图名)]：configs/exdark_subset.txt 与 exdark_mixed.txt 的全部图。"""
    out = []
    for key, rel in SUBSETS.items():
        p = ROOT / rel
        if p.exists():
            out += [(f"{iid}（{SUBSET_NAMES[key]}）", iid) for iid in p.read_text(encoding="utf-8").split()]
    return out


def _load_exdark(iid):
    """返回 (float 图, 缩放后的真值框)；口径同 detect_eval：长边限 MAX_SIDE，框乘同一比例。"""
    try:
        img, s = load_image(iid, MAX_SIDE)
        gt = [(c, *(v * s for v in box)) for c, *box in load_boxes(iid)]
    except (FileNotFoundError, OSError) as e:
        raise gr.Error(f"读不到 ExDark 的 {iid}（{e}）。数据放在 {DATA / 'ExDark'}") from e
    return img, gt


def pick_exdark(iid):
    """下拉框选图 → 把缩放后的图送进上传框。清空下拉框时不动上传框。"""
    if not iid:
        return gr.update()
    return _u8(_load_exdark(iid)[0])


def _draw(img, dets, gt=None):
    canvas = _u8(img).copy()
    for c, x1, y1, x2, y2 in gt or []:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), GT_COLOR, 2)
        cv2.putText(canvas, f"GT {c}", (int(x1) + 2, max(12, int(y2) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    GT_COLOR, 1, cv2.LINE_AA)
    for c, s, x1, y1, x2, y2 in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(canvas, p1, p2, DET_COLOR, 2)
        cv2.putText(canvas, f"{c} {s:.2f}", (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    DET_COLOR, 1, cv2.LINE_AA)
    return canvas


def eval_single(gt, dets, conf, iou_thr=IOU_EVAL):
    """
    单图评估。逐类调用 det_metrics._match，统计规则照抄 evaluate：只计真值里出现的类，
    置信度 ≥ conf 的检测参与 TP/FP，P = TP/(TP+FP)，R = TP/真值数。
    """
    tp = fp = n_gt = 0
    for c in EXDARK_CLASSES:
        scored, n = _match({0: gt}, {0: dets}, c, iou_thr)
        if n == 0:
            continue
        keep = [t for s, t in scored if s >= conf]
        tp += sum(keep)
        fp += len(keep) - sum(keep)
        n_gt += n
    return {"真值数": n_gt, "TP": tp, "FP": fp, "FN": n_gt - tp,
            "Precision": round(tp / max(tp + fp, 1), 3), "Recall": round(tp / max(n_gt, 1), 3)}


def page_detect(img_u8, exdark_id, ckpt, tau_l, tau_h, sigma):
    if img_u8 is None:
        return None, None, None, None, ""
    if tau_h <= tau_l:
        raise gr.Error("需要 τh > τl")
    img, gt = None, None
    if exdark_id:
        ex, ex_gt = _load_exdark(exdark_id)
        # 上传框里仍是下拉框载入的那张图（PNG 无损往返），才用它的标注；否则视为用户换了图
        if img_u8.shape == ex.shape and np.abs(img_u8.astype(np.int16) - _u8(ex)).mean() < 1:
            img, gt = ex, ex_gt
    if img is None:
        img = _prep(img_u8)
    img, y, fused, *_ = _run(img, ckpt, tau_l, tau_h, sigma)
    conf = CFG["detector"]["pr_conf"]
    det, rows, outs = get_det(), [], []
    for name, im in [("原图", img), ("Multinex", to_numpy(y)), ("LAM", to_numpy(fused))]:
        t0 = time.perf_counter()
        d = det(im)
        ms = (time.perf_counter() - t0) * 1000
        outs.append(_draw(im, d, gt))
        row = {"输入": name, "检测数": len(d), "平均置信度": round(float(np.mean([z[1] for z in d])), 3) if d else 0,
               "类别": "、".join(sorted({z[0] for z in d})), "检测耗时 ms": round(ms, 1)}
        if gt is not None:
            row.update(eval_single(gt, d, conf))
        rows.append(row)
    legend = f"绿框：检测（类别 置信度，置信度 ≥ {conf}）"
    if gt is None:
        note = f"{legend}。无标注，不计算评估。要看评估，从上方下拉框选 ExDark 测试子集的图。"
    else:
        note = (f"{legend}；品红框：真值（GT 类别）。已载入 ExDark 标注 {exdark_id}，真值 {len(gt)} 个，"
                f"图与框按长边 {MAX_SIDE} 同比例缩放。评估口径同 experiments/det_metrics.evaluate："
                f"置信度 ≥ {conf}，IoU ≥ {IOU_EVAL}，按置信度贪心匹配，FP 只计真值里出现的类。"
                f"**单张图的评估只作演示，正式 mAP 见实验分析页。**")
    return outs[0], outs[1], outs[2], pd.DataFrame(rows), note


# ============================================================
# 页面三：实验分析（只读 outputs/metrics.json）
# ============================================================
METRICS = OUT / "metrics.json"


def _load_metrics():
    return json.loads(METRICS.read_text(encoding="utf-8")) if METRICS.exists() else {}


def result_tags():
    """metrics.json 里的结果版本，如 enhance/test_win_v0 → win_v0；正式版本排第一。"""
    tags = sorted({k.split("/", 1)[1].split("_", 1)[1] for k in _load_metrics() if "/" in k and "_" in k})
    off = CFG.get("official_tag")
    return ([off] if off in tags else []) + [t for t in tags if t != off]


def page_analysis(tag):
    data = _load_metrics()
    if not data:
        return pd.DataFrame(), pd.DataFrame(), None, [], "还没有 outputs/metrics.json，先运行 experiments 下的脚本。"
    mine = {k: e for k, e in data.items() if k.endswith(f"_{tag}")}
    enh = [{"实验": k, "方法": m, **{x: round(v[x], 4) for x in ("psnr", "ssim", "lpips", "time_ms")}}
           for k, e in mine.items() if k.startswith("enhance/") for m, v in e["methods"].items()]
    det = [{"实验": k, "方法": m, **{x: round(v[x], 4) for x in ("map50", "precision", "recall", "clip_bright", "dark_mean")}}
           for k, e in mine.items() if k.startswith("detect/") for m, v in e["methods"].items()]
    df_e, df_d = pd.DataFrame(enh), pd.DataFrame(det)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, df, key, metric, color in [(axes[0], df_e, f"enhance/test_{tag}", "psnr", "#4C72B0"),
                                       (axes[1], df_d, f"detect/main_{tag}", "map50", "#55A868")]:
        part = df[df["实验"] == key] if len(df) else df
        if len(part):
            ax.bar(part["方法"], part[metric], color=color)
            ax.set_title(f"{metric.upper()} · {key}")
            ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    figs = sorted((OUT / "figures" / tag).glob("*.png"))
    gallery = [(str(p), p.stem) for p in figs]
    note = f"结果版本：{tag}（正式版本为 {CFG.get('official_tag')}）。数据来源：{METRICS.relative_to(ROOT)}"
    if not figs:
        note += f"；还没有报告图，运行 python -m experiments.report_figs --tag {tag}"
    return df_e, df_d, fig, gallery, note


def _export_files(tag):
    """
    导出清单 [(源文件, zip 内相对 outputs 的路径)]：
      outputs/<实验>/<split>_<版本>/ 与 outputs/<实验>/<版本>/ 顶层的 .json/.csv（summary、per_image、tune_dev 网格），
      不含 detections.json（逐框原始检测，约 7 MB）与 images/；outputs/stats/<版本>/、outputs/figures/<版本>/ 整目录。
    """
    files = []
    for d in sorted(p for p in OUT.glob("*/*") if p.is_dir() and (p.name == tag or p.name.endswith(f"_{tag}"))):
        whole = d.parent.name in ("stats", "figures")
        for f in sorted(d.rglob("*") if whole else d.iterdir()):
            if f.is_file() and (whole or (f.suffix in (".json", ".csv") and f.name != "detections.json")):
                files.append((f, f.relative_to(OUT).as_posix()))
    return files


def export_results(tag):
    """把一个结果版本打成 zip，写到系统临时目录（不写 outputs），返回 (zip 路径, 说明)。"""
    if not tag:
        raise gr.Error("先选结果版本")
    entries = {k: e for k, e in _load_metrics().items() if k.endswith(f"_{tag}")}
    files = _export_files(tag)
    if not entries and not files:
        raise gr.Error(f"版本 {tag} 没有结果")
    root = f"nvx_results_{tag}"
    path = Path(tempfile.mkdtemp(prefix="nvx_export_", dir=TMP)) / f"{root}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{root}/metrics_{tag}.json", json.dumps(entries, ensure_ascii=False, indent=2))
        for f, arc in files:
            z.write(f, f"{root}/{arc}")
    note = (f"已导出版本 {tag}：metrics.json 中 {len(entries)} 个实验条目 + {len(files)} 个结果文件"
            f"（{path.stat().st_size / 1024:.0f} KB）。zip 在系统临时目录，outputs/ 未改动。")
    return str(path), note


# ============================================================
# 页面四：视频（可选）。逐帧 Multinex + LAM，不加任何时序平滑
#   cv2 读写视频不支持非 ASCII 路径：输入先复制到 TMP 下的 ASCII 目录，输出也写在那里
# ============================================================
def _open_writer(path, fps, size):
    """
    先试 H.264（浏览器能放）：Windows 上 MSMF 后端自带编码器，FFMPEG 后端还需 openh264 DLL；
    都失败退到 mp4v（多数浏览器放不了，需下载后用播放器看）。返回 (writer, 编码说明)。
    """
    for api, fourcc in [(cv2.CAP_MSMF, "avc1"), (cv2.CAP_FFMPEG, "avc1"), (cv2.CAP_ANY, "mp4v")]:
        w = cv2.VideoWriter(str(path), api, cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w, f"{fourcc}（{w.getBackendName()}）"
        w.release()
    raise gr.Error("OpenCV 无法创建 mp4 写入器")


def _label(img_u8, text):
    """左上角写列名（cv2 只能写 ASCII）。"""
    cv2.rectangle(img_u8, (0, 0), (12 + 11 * len(text), 26), (0, 0, 0), -1)
    cv2.putText(img_u8, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img_u8


def page_video(path, ckpt, tau_l, tau_h, sigma, with_mx=False):
    """返回 (并排 mp4 路径, 说明)。最多处理前 VIDEO_MAX_FRAMES 帧，长边缩到 VIDEO_MAX_SIDE（宽高取偶数）。"""
    if not path:
        return None, ""
    if tau_h <= tau_l:
        raise gr.Error("需要 τh > τl")
    work = Path(tempfile.mkdtemp(prefix="nvx_video_", dir=TMP))
    src = work / f"input{Path(path).suffix.lower()}"
    shutil.copyfile(path, src)
    dst = work / "side_by_side.mp4"
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise gr.Error("OpenCV 读不了这个视频")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 120 else 25.0
    net, writer, n, ms, truncated = get_net(ckpt), None, 0, 0.0, False
    names = ["Input"] + (["Multinex"] if with_mx else []) + ["Multinex+LAM"]
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if n == VIDEO_MAX_FRAMES:
                truncated = True
                break
            if writer is None:
                h0, w0 = bgr.shape[:2]
                s = min(1.0, VIDEO_MAX_SIDE / max(h0, w0))
                size = (max(2, int(w0 * s) // 2 * 2), max(2, int(h0 * s) // 2 * 2))
                writer, codec = _open_writer(dst, fps, (size[0] * len(names), size[1]))
            frame = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x = to_tensor(img, DEV)
            with Timer(DEV) as t:
                y = enhance(net, x)
                fused, _, _ = lam_fuse(x, y, tau_l, tau_h, sigma, "smooth")
            ms += t.ms
            cols = [img] + ([to_numpy(y)] if with_mx else []) + [to_numpy(fused)]
            row = np.concatenate([_label(_u8(c), k) for c, k in zip(cols, names)], axis=1)
            writer.write(cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
            n += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if n == 0:
        raise gr.Error("视频里没有读到帧")
    info = (f"处理 {n} 帧，{fps:.1f} fps，原尺寸 {w0}×{h0} → 每列 {size[0]}×{size[1]}｜"
            f"Multinex + LAM 平均每帧 {ms / n:.1f} ms（{DEV}，含首帧预热）｜编码 {codec}｜列：{' | '.join(names)}")
    if truncated:
        info += f"\n\n**视频超过 {VIDEO_MAX_FRAMES} 帧，只处理了前 {VIDEO_MAX_FRAMES} 帧。**"
    if codec.startswith("mp4v"):
        info += "\n\nH.264 编码器不可用，退到 mp4v：浏览器多半放不了，请下载后用播放器看。"
    return str(dst), info


# ============================================================
# 界面
# ============================================================
def _examples():
    ex = []
    lol = DATA / "LOLv1/Test/input/1.png"
    if lol.exists():
        ex.append([str(lol)])
    mixed = ROOT / "configs/exdark_mixed.txt"
    if mixed.exists():
        p = DATA / "ExDark/JPEGImages/IMGS" / mixed.read_text(encoding="utf-8").split()[0]
        if p.exists():
            ex.append([str(p)])
    return ex


def build():
    ckpts = list(CHECKPOINTS)
    with gr.Blocks(title="NightVision-X") as demo:
        gr.Markdown("# NightVision-X：局部自适应低光照增强与视觉感知\nMultinex 预训练增强 + LAM 局部亮度融合 + YOLO 检测。全部使用预训练模型，不训练。")
        with gr.Row():
            ckpt = gr.Dropdown(ckpts, value=CFG["checkpoints"]["real"], label="Multinex 权重")
            tau_l = gr.Slider(0.0, 0.9, CFG["lam"]["tau_l"], step=0.01, label="τl（低亮度阈值）")
            tau_h = gr.Slider(0.05, 1.0, CFG["lam"]["tau_h"], step=0.01, label="τh（高亮度阈值）")
            sigma = gr.Slider(0, 60, CFG["lam"]["sigma"], step=1, label="σ（局部光照平滑，像素）")
        with gr.Tab("图像增强"):
            inp = gr.Image(label="上传低光照图片", type="numpy")
            gr.Examples(_examples(), inputs=inp)
            btn = gr.Button("增强", variant="primary")
            with gr.Row():
                o_in, o_mx, o_lam = gr.Image(label="原图"), gr.Image(label="Multinex"), gr.Image(label="Multinex + LAM")
            with gr.Row():
                o_a, o_l = gr.Image(label="LAM 权重 α（亮=用增强结果）"), gr.Image(label="局部光照 L")
            info = gr.Markdown()
            pri = gr.Gallery(label="Multinex 解析先验（各自按 1%–99% 分位拉伸）", columns=5, height="auto")
            btn.click(page_enhance, [inp, ckpt, tau_l, tau_h, sigma], [o_in, o_mx, o_lam, o_a, o_l, pri, info])
        with gr.Tab("目标检测"):
            exsel = gr.Dropdown(exdark_choices(), value=None, label="从 ExDark 测试子集选图（有标注）",
                                info="选中后载入该图（长边缩到 1280）与真值框，检测后给出单图评估；自己上传的图没有标注")
            # PNG 无损：page_detect 靠逐像素比对确认上传框里仍是选中的 ExDark 图
            dinp = gr.Image(label="上传图片", type="numpy", format="png")
            gr.Examples(_examples(), inputs=dinp)
            dbtn = gr.Button("检测", variant="primary")
            with gr.Row():
                d1, d2, d3 = gr.Image(label="原图检测"), gr.Image(label="Multinex 后检测"), gr.Image(label="LAM 后检测")
            dnote = gr.Markdown()
            dtab = gr.Dataframe(label="检测统计（单图评估只作演示；正式 mAP 见实验分析页）")
            exsel.change(pick_exdark, [exsel], [dinp])
            dinp.upload(lambda: None, None, [exsel])
            dbtn.click(page_detect, [dinp, exsel, ckpt, tau_l, tau_h, sigma], [d1, d2, d3, dtab, dnote])
        with gr.Tab("实验分析"):
            tags = result_tags()
            with gr.Row():
                tag = gr.Dropdown(tags, value=tags[0] if tags else None, label="结果版本")
                abtn = gr.Button("读取实验结果")
                ebtn = gr.Button("导出该版本结果（zip）")
            src = gr.Markdown()
            with gr.Row():
                efile = gr.File(label="导出文件：metrics 条目、各实验 summary/per_image、stats 与 figures")
                enote = gr.Markdown()
            t_e = gr.Dataframe(label="增强与消融（LOL-v1）")
            t_d = gr.Dataframe(label="下游检测（ExDark）")
            plot = gr.Plot()
            figs = gr.Gallery(label="报告图表（outputs/figures/<版本>/）", columns=3, height="auto", object_fit="contain")
            abtn.click(page_analysis, [tag], [t_e, t_d, plot, figs, src])
            ebtn.click(export_results, [tag], [efile, enote])
        with gr.Tab("视频（可选）"):
            gr.Markdown(f"短片逐帧做 Multinex + LAM（用顶部的权重与参数），输出原视频与 LAM 结果左右并排的 mp4。"
                        f"不加任何时序算法，帧间独立处理。最多处理前 {VIDEO_MAX_FRAMES} 帧，长边缩到 {VIDEO_MAX_SIDE}。")
            vinp = gr.Video(label="上传短视频", sources=["upload"])
            with gr.Row():
                vmx = gr.Checkbox(False, label="加 Multinex 列（原视频 | Multinex | LAM）")
                vbtn = gr.Button("逐帧增强", variant="primary")
            vout = gr.Video(label="并排结果")
            vinfo = gr.Markdown()
            vbtn.click(page_video, [vinp, ckpt, tau_l, tau_h, sigma, vmx], [vout, vinfo])
    return demo


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    build().launch(allowed_paths=[str(TMP)], server_name=PROFILE.get("server_name"), server_port=PROFILE.get("server_port"))
