"""
[INPUT]: 依赖项目源码（app.py、models、methods、analysis、experiments 中界面用到的模块）、configs/、
         third_party/Multinex 的网络定义与 4 套权重、models/weights/yolo26n.pt、data/ 中的 ExDark 子集与 LOL 示例图、
         outputs/ 中正式版本（params.yaml 的 official_tag）的结果文件；标准库 shutil
[OUTPUT]: 命令行脚本：python -m tools.build_modelscope <目标目录> [--tag <版本>]
          向目标目录（项目外，通常是魔搭创空间仓库的 git 克隆）写一份可在 CPU 上运行的部署包：
          界面源码、权重、180 张 ExDark 示例图与标注、结果文件、deploy_profile.yaml、requirements.txt、
          packages.txt、README.md（创空间卡片），并向 .gitattributes 补图片的 Git LFS 规则（保留平台原有规则）
[POS]: 魔搭创空间部署包的生成入口，与 package.py（课程提交 zip）并列。只复制界面运行所需的文件；
       目标目录里的 .git 保留，其余同名文件覆盖；拒绝写进项目目录本身
[PROTOCOL]: 变更时更新此头部，然后检查 CLAUDE.md
"""
import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MX = "third_party/Multinex"

# ============================================================
# 界面运行所需的源码与资源（相对项目根）
# ============================================================
CODE = [
    "app.py",
    "models/__init__.py", "models/multinex.py", "models/detector.py", "models/weights/yolo26n.pt",
    "methods/__init__.py", "methods/lam.py", "methods/baselines.py",
    "analysis/__init__.py", "analysis/prior_extractor.py",
    "experiments/__init__.py", "experiments/common.py", "experiments/exdark.py", "experiments/det_metrics.py",
    "experiments/detect_eval.py", "experiments/records.py",
    "configs/params.yaml", "configs/exdark_subset.txt", "configs/exdark_mixed.txt",
    f"{MX}/basicsr/models/archs/Multinex_arch.py",
    f"{MX}/Options/Multinex_LOL-v1.yaml", f"{MX}/Options/Multinex_LOL-v2-real.yaml",
    f"{MX}/Options/Multinex_LOL-v2-synthetic.yaml",
    f"{MX}/pretrained_weights/Multinex_LOL-v1.pth", f"{MX}/pretrained_weights/Multinex_LOL-v2-real.pth",
    f"{MX}/pretrained_weights/Multinex_LOL-v2-synthetic.pth", f"{MX}/pretrained_weights/Multinex_dagger_NoRef.pth",
    f"{MX}/LICENSE", f"{MX}/NOTICE",
    "data/LOLv1/Test/input/1.png",
]

# 2 核 CPU 上视频逐帧增强很慢：线上缩短帧数、降低分辨率
PROFILE = {"server_name": "0.0.0.0", "server_port": 7860, "video_max_frames": 60, "video_max_side": 480}

# 镜像已带 PyTorch、torchvision、OpenCV、NumPy、Pillow；只锁定界面依赖的版本
REQUIREMENTS = """gradio==6.33.0
ultralytics==8.4.233
pandas
matplotlib
pyyaml
"""
PACKAGES = """# OpenCV 运行时依赖
libgl1
libglib2.0-0
# Linux 版 OpenCV 常缺 H.264 编码器；装 ffmpeg 后 Gradio 会把视频页输出转成浏览器能播放的格式
ffmpeg
"""
GITATTRIBUTES = "".join(f"*.{e} filter=lfs diff=lfs merge=lfs -text\n"
                        for e in ("pth", "pt", "jpg", "JPG", "jpeg", "JPEG", "png", "PNG"))


def readme(tag):
    return f"""---
domain:
- cv
tags:
- 低光照增强
- 目标检测
- 夜间监控
- Gradio
license: other
deployspec:
  entry_file: app.py
---

# NightVision-X：夜间道路监控的低光照增强与检测

计算机视觉与人工智能基础课程期末大作业的在线演示。夜间道路监控画面里同时有路灯、积水反光这样的强光，和路边看不清的暗角。直接用增强网络提亮，暗处变清楚了，亮处却会被打白。本项目在增强网络之后加了一个局部融合模块 LAM：原图本来就亮的地方保留原图，暗的地方用增强结果。

- **增强**：Multinex（Brateanu, CVPR 2026）官方预训练权重，4.5 万参数。
- **LAM**（本项目自研）：按原图局部亮度算混合权重 α，暗处 α=1 用增强结果，亮处 α=0 保留原图。不训练。
- **检测**：YOLO26n（COCO 预训练），比较增强前后的检测效果。

## 四个页面

1. **图像增强**：上传夜景，并排看原图、Multinex、LAM，以及权重图 α、局部光照图和 Multinex 的 9 个解析先验。顶部可调 τl、τh、σ。
2. **目标检测**：增强前后的检测框与耗时。从下拉框选 ExDark 示例图时，同时画出真值框并给出单图的检对、误检、漏检。
3. **实验分析**：正式版本（{tag}）的全部实验结果、报告图，可导出 zip。
4. **视频**：短片逐帧增强，原片与结果左右并排。线上为免费 CPU，最多处理 {PROFILE["video_max_frames"]} 帧、长边 {PROFILE["video_max_side"]} 像素。

## 运行环境

免费 CPU（2 核）上 Multinex 处理一张 600×400 的图约 1 秒，大图需要几秒。空间一段时间没人访问会休眠，再次打开时需要等它启动。正式实验在 RTX 4060 上完成，数字见“实验分析”页。

## 许可与数据来源

- Multinex 代码与权重：PolyForm Noncommercial 1.0.0，仅限非商业的研究与教学使用（见 `{MX}/LICENSE`、`NOTICE`）。本空间为课程演示，不作商业用途。
- 示例图：ExDark 数据集（Loh & Chan, Computer Vision and Image Understanding 2019）中的 180 张，仅用于演示。
- 检测模型：Ultralytics YOLO26n（AGPL-3.0）。
"""


def copy(rel, dst):
    src = ROOT / rel
    if not src.is_file():
        raise SystemExit(f"缺文件：{src}")
    out = dst / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dst", help="目标目录（项目外，通常是创空间仓库的 git 克隆）")
    ap.add_argument("--tag", default=None, help="默认取 params.yaml 的 official_tag")
    args = ap.parse_args()
    dst = Path(args.dst).resolve()
    if dst == ROOT or ROOT in dst.parents:
        raise SystemExit("目标目录不能在项目里面。")
    cfg = yaml.safe_load((ROOT / "configs/params.yaml").read_text(encoding="utf-8"))
    tag = args.tag or cfg["official_tag"]
    dst.mkdir(parents=True, exist_ok=True)

    files = list(CODE)
    # ---- ExDark 示例：检测页下拉框列出的 180 张及其标注 ----
    for lst in ("configs/exdark_subset.txt", "configs/exdark_mixed.txt"):
        for iid in (ROOT / lst).read_text(encoding="utf-8").split():
            files += [f"data/ExDark/JPEGImages/IMGS/{iid}", f"data/ExDark/Annotations/LABLE/{iid}.xml"]
    # ---- 结果：metrics.json、正式版本的汇总与逐图记录、置信区间、报告图、调参记录 ----
    out = ROOT / "outputs"
    files.append("outputs/metrics.json")
    for d in sorted(out.glob(f"*/*_{tag}")) + sorted(out.glob(f"*/{tag}")):
        if d.parent.name in ("enhance", "detect", "stats", "figures", "tune_dev"):
            for f in sorted(d.iterdir()):
                if f.is_file() and f.suffix in (".json", ".csv", ".png", ".md") and f.name != "detections.json":
                    files.append(f.relative_to(ROOT).as_posix())
    for f in sorted((out / "tune_dev").rglob("*")):
        if f.is_file():
            files.append(f.relative_to(ROOT).as_posix())

    for rel in dict.fromkeys(files):
        copy(rel, dst)
    (dst / "deploy_profile.yaml").write_text(yaml.safe_dump(PROFILE, allow_unicode=True), encoding="utf-8")
    (dst / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (dst / "packages.txt").write_text(PACKAGES, encoding="utf-8")
    (dst / "README.md").write_text(readme(tag), encoding="utf-8")
    # 平台建空间时已写入一份 .gitattributes（权重等 LFS 规则）：保留原有规则，只补缺少的图片规则
    ga = dst / ".gitattributes"
    old = ga.read_text(encoding="utf-8") if ga.exists() else ""
    have = {l.split()[0] for l in old.splitlines() if l.strip()}
    extra = "".join(l + "\n" for l in GITATTRIBUTES.splitlines() if l.split()[0] not in have)
    ga.write_text(old.rstrip("\n") + ("\n" if old else "") + extra, encoding="utf-8")

    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(f"部署包已写到 {dst}：{len(set(files)) + 5} 个文件，{size / 1048576:.1f} MB（版本 {tag}）")


if __name__ == "__main__":
    main()
