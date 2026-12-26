# [INPUT]: photos 中的两张室内原图、权重、测量表及预缩放实验的 768 深度数组
# [OUTPUT]: results/optimize 下的尺寸搜索、原图取点核验、跨场景校准和误差图
# [POS]: 主实验后的独立对照，不覆盖原始预测。尺寸仅用 A 选取，校准固定用 768。
# [PROTOCOL]: Update this header on change, then check CLAUDE.md
import csv
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
import ultralytics
from ultralytics import YOLO

root = Path(__file__).resolve().parent
out = root / "results/optimize"
out.mkdir(exist_ok=True)
assert ultralytics.__version__ == "8.4.220"
model = YOLO(root / "yolo26n-depth.pt")
with (root / "measurements.csv").open() as f:
    rows = list(csv.DictReader(f))
points = {s: [r for r in rows if r["scene"] == s] for s in "AB"}
truth = {s: np.array([float(r["meters"]) for r in points[s]]) for s in "AB"}
paths = {s: root / "photos" / points[s][0]["image"] for s in "AB"}
photos = {s: np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")) for s,p in paths.items()}

def save(name, rows):
    with (out / (name + ".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def read_points(depth, scene):
    h,w = depth.shape
    values = []
    for point in points[scene]:
        x = round(int(point["x"]) * (w-1) / 1279)
        y = round(int(point["y"]) * (h-1) / 959)
        patch = depth[y-2:y+3,x-2:x+3]
        assert patch.shape == (5,5) and np.isfinite(patch).all() and patch.min() > 0
        values.append(float(np.median(patch)))
    return np.array(values)

def infer(source, size):
    return model.predict(source, imgsz=size, device="cpu", verbose=False)[0]

def direct(scene, size, flip=False):
    rgb = cv2.resize(photos[scene],(size,size),interpolation=cv2.INTER_LINEAR)
    result = infer(Image.fromarray(rgb[:,::-1] if flip else rgb),size)
    grid = torch.nn.functional.interpolate(result.depth.data[None,None],size=(960,1280),
        mode="bilinear", align_corners=True)[0,0].numpy()
    return grid[:,::-1] if flip else grid

def scores(pred, ref):
    diff = np.abs(pred-ref)
    return dict(mae_m=diff.mean(), absrel=(diff/ref).mean())

# 只用 A 的三个标记比较原方向与翻转后读数平均，选定一组设置后用于 B
search = []
for size in [768,960,1152,1280,1536,1920]:
    normal = read_points(direct("A",size),"A")
    flipped = read_points(direct("A",size,True),"A")
    for method,values in [("direct",normal),("flip_mean",(normal+flipped)/2)]:
        search.append(dict(size=size,method=method,A1=values[0],A2=values[1],A3=values[2],
                           **scores(values,truth["A"])))
save("search_A",search)
best = min(search,key=lambda row:row["mae_m"])
print("selected",best)
predictions = {"direct768":{}, "selected":{}, "calibrated768":{}}
checks = []
for scene in "AB":
    raw = photos[scene]
    for size in sorted({768,best["size"]}):
        grid = direct(scene,size)
        values = read_points(grid,scene)
        # 独立路径直接给 YOLO 文件名。在原始像素网格上核对采样、通道及网络输入
        original = infer(str(paths[scene]),size)
        np.testing.assert_array_equal(original.orig_img[:,:,::-1],raw)
        tensor = model.predictor.preprocess([original.orig_img])
        expected = torch.from_numpy(cv2.resize(raw,(size,size))).permute(2,0,1)[None].float()/255
        torch.testing.assert_close(tensor,expected,atol=0,rtol=0)
        native = read_points(original.depth.data.cpu().numpy(),scene)
        for r,v,n in zip(points[scene],values,native):
            checks.append(dict(point=scene+r["id"],size=size,grid_m=v,native_m=n,difference_m=abs(v-n)))
        if size == 768:
            np.testing.assert_allclose(grid,np.load(root/f"results/prescale/{scene}_768_direct.npy"),rtol=1e-4,atol=1e-4)
            predictions["direct768"][scene] = values
        if size == best["size"]:
            if best["method"] == "flip_mean":
                values = (values+read_points(direct(scene,size,True),scene))/2
            predictions["selected"][scene] = values
save("native_check",checks)

# 使用另一场景的实测值确定比例，目标场景的实测值仅用于评分
details, summary = [], []
for source,target in [("A","B"),("B","A")]:
    direct768 = predictions["direct768"]
    scale = np.median(truth[source]/direct768[source])
    predictions["calibrated768"][target] = scale*direct768[target]
    for i,r in enumerate(points[target]):
        details.append(dict(point=target+r["id"],truth_m=truth[target][i],scale_from=source,scale=scale,
                            **{key:pred[target][i] for key,pred in predictions.items()}))
for name,pred in predictions.items():
    for scenes in ("A","B","AB"):
        stats = scores(np.concatenate([pred[s] for s in scenes]),np.concatenate([truth[s] for s in scenes]))
        summary.append(dict(method=name,scene=scenes,**stats))
save("points",details)
save("summary",summary)

fig,axes = plt.subplots(1,2,figsize=(10,3.65),layout="constrained")
for ax,s in zip(axes,"AB"):
    ax.plot([0,3.25],[0,3.25],"--",color="#646f79",label="Measured")
    for (method,pred),color,label,marker in zip(predictions.items(),["#a54b25","#304967","#007467"],
            ["768",str(best["size"]),"768 calibrated"],["o","s","D"]):
        ax.plot(truth[s],pred[s],marker=marker,label=label,color=color,linewidth=1.6,markersize=5)
    ax.set(title="Scene "+s,xlabel="Measured (m)",ylabel="Predicted (m)",xlim=(0,3.3),ylim=(0,5.1))
    ax.grid(alpha=.2)
    ax.spines[["right","top"]].set_visible(False)
    ax.legend(fontsize=8,frameon=False,loc="upper left")
fig.savefig(out/"comparison.png",dpi=200)
plt.close(fig)
