"""[INPUT] 自摄实验的两张照片、六个卷尺距离和 AI 在 1280×960 画面上读出的纸面四角。
[OUTPUT] results/markers 逐点预测、照片轮廓、像素扰动试验。
[POS] 已知同类标记大小时的几何对照，独立于网络与 Depth8 评测。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import csv
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/markers'

def read(rel):
    with (ROOT/rel).open() as f:return list(csv.DictReader(f))

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)

def span(q):
    edges=np.linalg.norm(q-np.roll(q,-1,axis=-2),axis=-1)
    w=(edges[...,0]+edges[...,2])*.5
    h=(edges[...,1]+edges[...,3])*.5
    return {'height':h,'width':w,'geometric':np.sqrt(w*h)}

def estimate(lengths,z):
    c=np.median(z*lengths,axis=-1,keepdims=True)
    return c[...,::-1,:]/lengths

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    table=read('measurements.csv')
    raw=read('markers.csv')
    keys=[r['scene']+r['id'] for r in table]
    assert keys==[r['point'] for r in raw]==['A1','A2','A3','B1','B2','B3']
    truth=np.array([float(r['meters']) for r in table]).reshape(2,3)
    corners=np.array([list(map(int,list(r.values())[1:])) for r in raw]).reshape(2,3,4,2)
    imgs=[]
    for i,side in enumerate(['A','B']):
        im=ImageOps.exif_transpose(Image.open(ROOT/'photos'/table[3*i]['image'])).convert('RGB').resize((1280,960))
        draw=ImageDraw.Draw(im)
        for q in corners[i]:
            draw.line([tuple(p) for p in np.vstack([q,q[0]])],fill='#07ae92',width=3)
            for x,y in q:draw.ellipse((x-4,y-4,x+4,y+4),fill='#fc7125')
        imgs.append(im.crop((300,315,1240,765)))
    side=Image.new('RGB',(1890,450),'white')
    for i,im in enumerate(imgs):side.paste(im,(i*950,0))
    side.save(OUT/'corners.jpg',quality=94)
    rows=[];trials=[];rng=np.random.default_rng(27)
    for method,l in span(corners).items():
        pred=estimate(l,truth)
        for key,a,z,v in zip(keys,l.ravel(),truth.ravel(),pred.ravel()):
            rows.append(dict(point=key,method=method,px=a,measurement=z,prediction=v,error=abs(z-v)))
    for jitter in [0,1,2,4,8]:
        samples=corners+rng.uniform(-jitter,jitter,(2000,*corners.shape))
        for method,l in span(samples).items():
            e=abs(estimate(l,truth)-truth)
            mae=e.mean((1,2))
            trials.append(dict(method=method,jitter=jitter,median_mae=np.median(mae),
                               p95_mae=np.quantile(mae,.95),mean_absrel=(e/truth).mean()))
    write('measure.csv',rows);write('stability.csv',trials)
if __name__=='__main__':main()
