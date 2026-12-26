"""
[INPUT]: 依赖标准库 csv、json
[OUTPUT]: 对外提供 FIELDS、RecordWriter
[POS]: 开题第 15 节“逐样本记录”接口（三个科研接口之一）。enhance_eval、detect_eval、synth_eval 都用它写 per_image.csv（degradation 列记录数据条件或退化参数）；版本隔离靠 run_dir（已存在即拒绝），本类只管写
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import csv
import json
from pathlib import Path

FIELDS = [
    "image_id", "scene_id", "split", "model", "checkpoint", "method", "params",
    "degradation", "psnr", "ssim", "lpips", "time_ms", "output_path",
]


class RecordWriter:
    """每行一个 (样本, 方法)。params、degradation 以 JSON 字符串存。缺省字段留空。"""

    def __init__(self, path, fields=FIELDS):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fields = fields
        self.f = open(self.path, "w", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        self.w.writeheader()

    def write(self, **row):
        for k in ("params", "degradation"):
            if k in row and not isinstance(row[k], str):
                row[k] = json.dumps(row[k], ensure_ascii=False, sort_keys=True)
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
