"""
[INPUT]: 依赖 numpy；输入逐图的真值框与检测框
[OUTPUT]: 对外提供 iou_matrix、evaluate
[POS]: experiments 的检测评估。VOC 式全点插值 AP@IoU0.5，逐类平均为 mAP50；Precision/Recall 在固定置信度阈值上统计
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import numpy as np


def iou_matrix(a, b):
    """a: (N,4) b: (M,4)，xyxy。"""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _ap(rec, prec):
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _match(gts, dets, cls, iou_thr):
    """返回按置信度降序的 (score, is_tp) 列表与该类真值总数。"""
    scored, n_gt = [], 0
    for img_id, g in gts.items():
        gb = [x[1:] for x in g if x[0] == cls]
        n_gt += len(gb)
        db = sorted([d for d in dets.get(img_id, []) if d[0] == cls], key=lambda d: -d[1])
        used = np.zeros(len(gb), bool)
        ious = iou_matrix([d[2:] for d in db], gb) if db and gb else None
        for k, d in enumerate(db):
            tp = False
            if ious is not None:
                j = int(np.argmax(ious[k]))
                if ious[k, j] >= iou_thr and not used[j]:
                    used[j] = tp = True
            scored.append((d[1], tp))
    scored.sort(key=lambda s: -s[0])
    return scored, n_gt


def evaluate(gts, dets, classes, iou_thr=0.5, pr_conf=0.25):
    """
    gts:  {image_id: [(类名, x1, y1, x2, y2), ...]}
    dets: {image_id: [(类名, score, x1, y1, x2, y2), ...]}
    只对真值数 > 0 的类求平均。
    """
    per_class, tp_all, fp_all, gt_all = {}, 0, 0, 0
    for c in classes:
        scored, n_gt = _match(gts, dets, c, iou_thr)
        if n_gt == 0:
            continue
        tps = np.array([t for _, t in scored], float)
        ctp, cfp = np.cumsum(tps), np.cumsum(1 - tps)
        rec = ctp / n_gt if len(tps) else np.array([])
        prec = ctp / np.maximum(ctp + cfp, 1e-9) if len(tps) else np.array([])
        per_class[c] = {"ap50": _ap(rec, prec), "n_gt": n_gt}
        keep = [t for s, t in scored if s >= pr_conf]
        tp_all += sum(keep); fp_all += len(keep) - sum(keep); gt_all += n_gt
    return {
        "map50": float(np.mean([v["ap50"] for v in per_class.values()])) if per_class else 0.0,
        "precision": tp_all / max(tp_all + fp_all, 1),
        "recall": tp_all / max(gt_all, 1),
        "pr_conf": pr_conf,
        "per_class": per_class,
    }
