"""[INPUT] Depth8 自带训练与验证图、YOLO26n-depth 权重。
[OUTPUT] results/ensemble 的尺寸选择、逐图误差、预测和对照图。
[POS] 仅在训练组选择配置，禁止使用验证组或手机倍率选参。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from pathlib import Path
import csv, os
os.environ['YOLO_OFFLINE']='true'
import numpy as np
import cv2
import torch
from ultralytics import YOLO, __version__
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/ensemble'
DATA=ROOT/'depth8-png'
SIZES=(512,640,768,896,1024,1152,1280,1536)
def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader(); w.writerows(rows)

def inputs(path,split):
    im=cv2.imread(str(path))
    ref=cv2.imread(str(DATA/'depth'/split/(path.stem+'.png')),-1).astype(np.float64)/1000.
    assert im.shape[:2]==ref.shape and ref.max()>0
    return im,ref

def predict(model,im):
    predictions={}
    for size in SIZES:
        def run(x):
            return model.predict(x,device='cpu',imgsz=size,verbose=False)[0].depth.data.cpu().numpy().copy()
        a=run(im)
        predictions[str(size)]=a
        b=run(im[:,::-1].copy())[:,::-1]
        predictions[f'flip{size}']=(a+b)/2
    for key,ids in [('mid',[640,768,896]),('wide',[512,768,1024,1280,1536]),('high',[896,1024,1152,1280]),('all',SIZES)]:
        keys=[f'flip{i}' for i in ids]
        pred=np.stack([predictions[k] for k in keys])
        for fn in (np.mean,np.median):
            predictions[key+'_'+fn.__name__]=fn(pred,axis=0)
    return predictions

def score(pred,z):
    valid=z>0
    assert pred.shape==z.shape and np.isfinite(pred[valid]).all() and pred[valid].min()>0
    e=pred[valid]-z[valid]
    return dict(n=int(valid.sum()),mae=np.abs(e).mean(),rmse=np.sqrt((e*e).mean()),
        absrel=(np.abs(e)/z[valid]).mean(),delta1=(np.maximum(pred[valid]/z[valid],z[valid]/pred[valid])<1.25).mean())

def main():
    assert __version__=='8.4.220'
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    m=YOLO(str(ROOT/'yolo26n-depth.pt'))
    tr=sorted((DATA/'images/train').glob('*.jpg'));va=sorted((DATA/'images/val').glob('*.jpg'))
    assert len(tr)==len(va)==4
    m.predict(str(tr[0]),device='cpu',imgsz=768,verbose=False)
    fits=[]
    for path in tr:
        im,z=inputs(path,'train')
        pred=predict(m,im)
        for k,v in pred.items():
            fits.append(dict(image=path.stem,method=k,**score(v,z)))
    write('train.csv',fits)
    rank=sorted((dict(method=k,mae=np.mean([r['mae'] for r in fits if r['method']==k])) for k in pred),key=lambda r:r['mae'])
    write('ranking.csv',rank)
    best=rank[0]['method']
    print('selected',rank[:3],flush=True)
    groups=list(dict.fromkeys(['768','flip768','mid_mean','all_median',best]))
    fig,axes=plt.subplots(4,5,figsize=(11.6,7.4),layout='constrained')
    rows=[]
    for i,path in enumerate(va):
        im,z=inputs(path,'val')
        pred=predict(m,im)
        old=ROOT/'results/validate'/(path.stem+'.npz')
        if old.exists():
            np.testing.assert_allclose(pred['768'],np.load(old)['p768'],rtol=2e-4,atol=1e-4)
        for k in groups:
            rows.append(dict(image=path.stem,method=k,**score(pred[k],z)))
        np.savez_compressed(OUT/f'v{i+1}.npz',pred=pred[best],median=pred['all_median'])
        for j,v in enumerate([im[:,:,::-1],z,pred['768'],pred['all_median'],np.where(z>0,abs(pred['768']-z)-abs(pred['all_median']-z),np.nan)]):
            ax=axes[i,j]
            if j==0:ax.imshow(v)
            elif j<4:ax.imshow(v,vmin=0,vmax=6,cmap='magma')
            else:ax.imshow(v,vmin=-.55,vmax=.55,cmap='RdBu')
            ax.set(xticks=[],yticks=[])
            if i==0:ax.set_title(['RGB','Ref (0-6 m)','768','8 scales','Error drop (m)'][j])
            if j==0:ax.set_ylabel('V'+str(i+1))
    write('val.csv',rows)
    avg=[dict(method=k,**{q:np.mean([r[q] for r in rows if r['method']==k]) for q in ['mae','absrel','rmse','delta1']}) for k in groups]
    print(avg,flush=True);write('scores.csv',avg)
    fig.savefig(OUT/'compare.png',dpi=145);plt.close(fig)

if __name__=='__main__':main()
