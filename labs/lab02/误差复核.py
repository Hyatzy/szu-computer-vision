# [INPUT]: 主实验的原图、权重、测点表、保存的深度与统计结果
# [OUTPUT]: 误差复核.csv、预缩放汇总表、逐点误差图及直接缩放深度数组
# [POS]: 独立于 run.py，检验预缩放和窗口大小对六点读数的影响
# [PROTOCOL]: Update this header on change, then check CLAUDE.md
from pathlib import Path
import csv
from statistics import median, mean
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
import ultralytics
from ultralytics import YOLO

root = Path(__file__).resolve().parent
data = root if (root / "measurements.csv").exists() else root / "提交"
results = data / "results"
audit = results / "prescale"
audit.mkdir(exist_ok=True)
assert ultralytics.__version__ == "8.4.220"
model = YOLO(data / "yolo26n-depth.pt")
assert model.task == "depth"

def read_rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def predict(image, size):
    result = model.predict(image, imgsz=size, device="cpu", verbose=False)[0]
    d = result.depth.data.cpu().numpy()
    assert d.shape == (image.height, image.width)
    return d

def sample(d, x, y, radius=2):
    values = [float(d[j,i]) for j in range(y-radius,y+radius+1)
              for i in range(x-radius,x+radius+1)]
    # 六个点所有测试窗口内均应为有限正值
    assert min(values) > 0 and np.isfinite(values).all()
    return median(values)

def metrics(rows, key):
    diffs = [abs(p[key]-p["true_m"]) for p in rows]
    return mean(diffs), mean(err/p["true_m"] for err,p in zip(diffs,rows))

points = read_rows(data/"measurements.csv")
records = []
comparison = []
for summary in read_rows(results/"summary.csv"):
    size = int(summary["size"])
    bus = predict(Image.open(data/"bus.jpg").convert("RGB"), size)
    print("bus",size,np.median(bus))
    group = []
    for scene in "AB":
        rows = [r for r in points if r["scene"]==scene]
        raw = ImageOps.exif_transpose(Image.open(data/"photos"/rows[0]["image"])).convert("RGB")
        small = raw.copy()
        small.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        d = predict(small,size)
        saved = np.load(results/f"{scene}_{size}.npy")
        print(scene,size,"max difference",float(abs(d-saved).max()))
        np.testing.assert_allclose(d,saved,atol=1e-4,rtol=1e-4)
        # 两条输入路径都交给相同的方形输入与相同的输出网格，消除取点范围差异
        def same_grid(image):
            square = cv2.resize(np.asarray(image),(size,size),interpolation=cv2.INTER_LINEAR)
            square_d = predict(Image.fromarray(square),size)
            return torch.nn.functional.interpolate(torch.tensor(square_d)[None,None],
                size=d.shape,mode="bilinear",align_corners=True)[0,0].numpy()
        np.testing.assert_allclose(same_grid(small),d,atol=1e-5,rtol=1e-5)
        direct = same_grid(raw)
        np.save(audit / f"{scene}_{size}_direct.npy", direct)
        for r in rows:
            x,y=int(r["x"]),int(r["y"])
            group.append(dict(size=size,point=scene+r["id"],x=x,y=y,true_m=float(r["meters"]),
                notebook_m=sample(d,x,y),direct_m=sample(direct,x,y),window21_m=sample(d,x,y,10),
                window41_m=sample(d,x,y,20),minimum_frame_m=float(d.min())))
    assert len(group)==6
    np.testing.assert_allclose(metrics(group,"notebook_m"),[float(summary["MAE_m"]),float(summary["AbsRel"])],atol=1e-5)
    for key in ["notebook_m","direct_m","window21_m","window41_m"]:
        print(size,key,metrics(group,key),max(abs(r[key]-r["notebook_m"]) for r in group))
    base, rel = metrics(group, "notebook_m")
    direct_mae, direct_rel = metrics(group, "direct_m")
    improved = sum(abs(r["direct_m"]-r["true_m"]) < abs(r["notebook_m"]-r["true_m"]) for r in group)
    comparison.append(dict(size=size, n=len(group), improved=improved, notebook_mae_m=base,
        direct_mae_m=direct_mae, reduction=1-direct_mae/base, notebook_absrel=rel, direct_absrel=direct_rel))
    records.extend(group)
with (root/"误差复核.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=records[0].keys())
    w.writeheader()
    w.writerows(records)
with (audit/"summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=comparison[0].keys())
    w.writeheader()
    w.writerows(comparison)

# 两档尺寸使用同一误差轴，保留 A2 小幅上升的情况
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1,2,figsize=(10.6,3.3),layout="constrained")
for ax, entry in zip(axes,comparison):
    pts=[p for p in records if p["size"]==entry["size"]]
    y=np.arange(len(pts))
    for offset,key,color,label in [(-.18,"notebook_m","#304967","1280 px first"),
                                   (.18,"direct_m","#108173","Direct")]:
        bars=ax.barh(y+offset,[abs(p[key]-p["true_m"]) for p in pts],height=.33,color=color,label=label)
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
    ax.set(yticks=y,yticklabels=[p["point"] for p in pts],xlim=(0,6.2),ylim=(5.6,-.6),
           xlabel="Absolute error (m)")
    ax.set_title(f"imgsz = {entry['size']}",loc="left",weight="bold",pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e2e7ec")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower right",bbox_to_anchor=(1,1),frameon=False,ncol=2,fontsize=9)
fig.savefig(audit/"errors.png",dpi=220)
plt.close(fig)
