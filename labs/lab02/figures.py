# [INPUT]: run.py 生成的深度数组、测点表及缩放图
# [OUTPUT]: 实测位置示意与最大误差处局部对照
# [POS]: 报告插图，独立运行时复用已有推理结果
# [PROTOCOL]: Update this header on change, then check CLAUDE.md
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import csv
rows=list(csv.DictReader(open('results/points.csv')))
fig,axes=plt.subplots(1,2,figsize=(10,2.6),layout="constrained")
for ax,scene in zip(axes,"AB"):
    ax.axvline(0,color='#222b42',lw=3)
    for i,r in enumerate(rows):
        if r['scene']!=scene: continue
        z=float(r['meters'])
        j=i%3
        ax.annotate('',(z,j),(0,j),arrowprops=dict(arrowstyle='<->',color='#127a82'))
        ax.plot(z,j,marker='|',ms=24,mew=4,color='#222b42')
        ax.text(z+.08,j,f"{z:.1f} m",va="center")
    ax.set(yticks=[0,1,2],yticklabels=['#1','#2','#3'],xlim=(-.08,3.6),ylim=(-.5,2.5),xlabel=scene+"    /    Camera plane at 0     →     Z (m)")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
fig.savefig('results/layout.png',dpi=180)
plt.close()
r=max(rows,key=lambda p:float(p['abs_384']))
x,y=int(r['x']),int(r['y'])
fig,axes=plt.subplots(1,3,figsize=(10,2.9),layout='constrained')
photo=Image.open('photos/'+r['image']).resize((1280,960),Image.Resampling.LANCZOS)
for ax,k in zip(axes,['RGB','384','768']):
    if k=='RGB': ax.imshow(photo)
    else: im=ax.imshow(np.load('results/'+r['scene']+'_'+k+'.npy'),vmin=0,vmax=15,cmap='magma')
    ax.plot(x,y,'c+',ms=10)
    ax.set(xlim=(x-96,x+96),ylim=(y+75,y-75),title=k)
    ax.axis('off')
fig.colorbar(im,ax=axes,label="Depth (m)")
fig.savefig("results/detail.png",dpi=180)
with open("results/glass.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["size","x","y","median_21px_m"])
    for k in (384,768):
        d=np.load(f"results/C_{k}.npy")
        for y in (210,245,280,320):
            w.writerow([k,500,y,np.median(d[y-10:y+11,490:511])])
