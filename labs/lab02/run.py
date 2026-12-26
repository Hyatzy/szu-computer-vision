# [INPUT]: photos、实测表、官方权重及街景
# [OUTPUT]: results 下的深度数组、标注、对照图和统计表
# [POS]: 复用课程 Notebook 的读图和推理函数，离线评估两档输入尺寸
# [PROTOCOL]: Update this header on change, then check CLAUDE.md
import csv, ultralytics
assert ultralytics.__version__ == "8.4.220"
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import requests
from ultralytics import YOLO

WEIGHTS = "yolo26n-depth.pt"
DEVICE = "cpu"  # Colab GPU 运行时可改为 0
PHOTO_MAX_EDGE = 1280

model = YOLO(WEIGHTS)


def read_photo(source):
    with Image.open(source) as original:
        if original.format not in {"JPEG", "PNG"}:
            raise ValueError("请提供 JPG 或 PNG 照片。")
        photo = ImageOps.exif_transpose(original).convert("RGB")
    photo.thumbnail((PHOTO_MAX_EDGE, PHOTO_MAX_EDGE), Image.Resampling.LANCZOS)
    return photo


def infer_depth_m(photo, *, imgsz, device):
    result = model.predict(source=photo, imgsz=imgsz, device=device, verbose=False)[0]
    if result.depth is None:
        raise RuntimeError("没有深度输出。请确认加载了 yolo26n-depth.pt。")
    depth_m = result.depth.data.float().cpu().numpy()
    if depth_m.shape != (photo.height, photo.width):
        raise RuntimeError("深度数组与输入照片的分辨率不同。")
    return depth_m, result.speed
BUS_URL = "https://ultralytics.com/images/bus.jpg"


def show_depth(photo, depth_m):
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if not valid.any():
        raise ValueError("深度数组里没有有效的正值。")
    low, high = np.percentile(depth_m[valid], [2, 98])
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), layout="constrained")
    axes[0].imshow(photo)
    axes[0].set_title("Input photo")
    colors = axes[1].imshow(
        np.ma.masked_where(~valid, depth_m),
        cmap="magma", vmin=low, vmax=high if high > low else low + 1,
    )
    axes[1].set_title("Estimated depth (brighter = farther)")
    for axis in axes:
        axis.axis("off")
    fig.colorbar(colors, ax=axes[1], shrink=0.75, label="Depth (m)")
    # 由下方 savefig 保存图像



out = Path("results")
out.mkdir(exist_ok=True)
bus_photo = read_photo("bus.jpg")
bus_depth_m, bus_speed = infer_depth_m(bus_photo, imgsz=768, device=DEVICE)
np.save(out/"bus_depth_m.npy",bus_depth_m)
show_depth(bus_photo,bus_depth_m)
plt.savefig(out/"bus.png",dpi=160)
plt.close()

def sample(d,x,y):
    patch = d[y-2:y+3, x-2:x+3]
    assert patch.shape == (5,5)
    good = patch[np.isfinite(patch) & (patch>0)]
    return float(np.median(good)) if good.size else np.nan

def errors(pred, truth):
    diff = np.abs(np.array(pred)-truth)
    return diff.mean(), (diff/truth).mean()

assert np.allclose(errors([1,3],[1,2]),[.5,.25])
print("check",errors([1,3],[1,2]))
rows = list(csv.DictReader(open("measurements.csv")))
sizes = [384,768]
times = []
for scene in "ABC":
    points = [r for r in rows if r["scene"]==scene]
    photo = read_photo(Path("photos")/(points[0]["image"] if points else "IMG_20261223_100842.jpg"))
    fig,axes = plt.subplots(1,3,figsize=(12,5.7 if scene=="C" else 3.6),layout="constrained")
    axes[0].imshow(photo)
    axes[0].set_title(scene+"   /   RGB")
    for ax in axes:
        ax.axis("off")
        for row in points:
            x,y=int(row["x"]),int(row["y"])
            ax.plot(x,y,'+',color='cyan',ms=9,mew=1.6,zorder=4)
            ax.text(x,y-[220,115,74][int(row["id"])-1],row['id'],ha="center",color="white",bbox=dict(fc="#122239",ec="none",pad=2))
    for ax,size in zip(axes[1:],sizes):
        if scene=="A":
            samples=[]
            for i in range(7):
                depth,speed=infer_depth_m(photo,imgsz=size,device=DEVICE)
                samples.append(speed["inference"])
            times.append([size,*samples,np.median(samples[2:])])
        else:
            depth,_=infer_depth_m(photo,imgsz=size,device=DEVICE)
        np.save(out/f"{scene}_{size}.npy",depth)
        print(scene,size,depth.shape,np.percentile(depth,[0,50,100]))
        for r in points:
            r[size]=sample(depth,int(r['x']),int(r['y']))
        im=ax.imshow(depth,cmap='magma',vmin=0,vmax=15)
        ax.set_title(f"imgsz = {size}")
    fig.colorbar(im,ax=axes,label="Depth (m)",shrink=.85)
    fig.savefig(out/f"{scene}.png",dpi=200)
    plt.close(fig)
def save(name,header,data):
    with open(out/(name+".csv"),"w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(header)
        writer.writerows(data)
for r in rows:
    r["common"]=all(np.isfinite(r[s]) for s in sizes)
    for s in sizes:
        r[f"abs_{s}"]=abs(r[s]-float(r["meters"]))
save("points",rows[0].keys(),[r.values() for r in rows])
save("timing",["size","warm1","warm2",1,2,3,4,5,"median_ms"],times)
common=[r for r in rows if r['common']]
summary=[]
for s,t in zip(sizes,times):
    metrics=errors([r[s] for r in common],[float(r["meters"]) for r in common])
    valid=sum(np.isfinite(r[s]) for r in rows)
    summary.append([s,valid,len(rows)-valid,len(common),*metrics,t[-1]])
save("summary",["size","valid","invalid","common","MAE_m","AbsRel","median_ms"],summary)
import figures  # 生成测距示意和最大误差局部图
