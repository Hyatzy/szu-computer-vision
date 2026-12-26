"""[INPUT] 本地 YOLO26n-depth、Depth8 预定义训练组和验证组。
[OUTPUT] 独立倍率、各图误差、一次移除一张训练图的敏感性。
[POS] 给同一权重固定五种推理方法。NYU 复核复用本文件的预处理和误差约定。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import os
os.environ['YOLO_OFFLINE']='true'
from pathlib import Path
import cv2
import numpy as np
from selfcal import ROOT,OUT,write

DATA=ROOT/'depth8-png'
METHODS = ('square768','square640','square640_flip','rect768','rect768_flip')
CALLS = dict(zip(METHODS,(1,1,2,1,2)))

def create_model():
    import torch
    from ultralytics import YOLO, __version__
    assert __version__=='8.4.220', '请使用实验二固定版本'
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    weight=ROOT/'yolo26n-depth.pt'
    assert weight.is_file()
    return YOLO(str(weight))

def predict(model,image,single=False):
    def run(im,h,w):
        result=model.predict(im,imgsz=(h,w),device='cpu',verbose=False)[0]
        p=result.depth.data.cpu().float().numpy().copy()
        assert p.shape==image.shape[:2] and np.isfinite(p).all() and p.min()>0
        return p
    a=run(image,768,768)
    if single:
        return a[None]
    flipped=image[:,::-1].copy()
    b=run(image,640,640)
    c=run(flipped,640,640)[:,::-1]
    d=run(image,576,768)
    e=run(flipped,576,768)[:,::-1]
    return np.stack([a,b,(b+c)/2,d,(d+e)/2])

def metrics(truth,pred):
    z=np.asarray(truth,dtype=np.float64)
    p=np.asarray(pred,dtype=np.float64)
    assert z.shape==p.shape and z.min()>0 and p.min()>0 and np.isfinite(p).all()
    diff=p-z
    err=np.abs(diff)
    return dict(mae=err.mean(),absrel=np.mean(err/z),rmse=np.sqrt(np.mean(diff**2)),
                delta1=np.mean(np.maximum(p/z,z/p)<1.25),bias=diff.mean(),
                within20=np.mean(err<=.2),over=np.mean(diff>0))

def pool(rows):
    return {key:np.mean([r[key] for r in rows]) for key in
            ('mae','absrel','rmse','delta1','bias','within20','over')}

def dataset(part,model):
    paths=sorted((DATA/'images'/part).glob('*.jpg'))
    assert len(paths)==4
    samples=[]
    for i,p in enumerate(paths,1):
        frame=cv2.imread(str(p))
        pred=predict(model,frame)
        z=cv2.imread(str(DATA/'depth'/part/(p.stem+'.png')),-1).astype(np.float64)/1000
        good=(z>0)&np.isfinite(z)
        if part=='val':
            with np.load(ROOT/'results/validate'/(p.stem+'.npz')) as v:
                np.testing.assert_allclose(pred[0],v['p768'],atol=1e-4,rtol=2e-4)
        samples.append((p.stem,z[good],pred[:,good].astype(np.float64)))
    return samples

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    model=create_model()
    train=dataset('train',model)
    logs=np.stack([np.log(z[None,:]/p).mean(axis=1) for _,z,p in train])
    factors=np.exp(logs.mean(axis=0))
    write(OUT/'depth8_factors.csv',[dict(method=m,k=factors[j],calls=CALLS[m],
          **{f'T{i+1}':np.exp(v) for i,v in enumerate(logs[:,j])}) for j,m in enumerate(METHODS)])
    val=dataset('val',model)
    details=[];summary=[];folds=[]
    for j,name in enumerate(METHODS):
        for mode,k in [('raw',1.),('train',factors[j])]:
            rows=[]
            for idx,(image,z,p) in enumerate(val,1):
                rows.append(dict(method=name,cal=mode,k=k,frame='V'+str(idx),
                                 image=image,n=len(z),**metrics(z,k*p[j])))
            details.extend(rows)
            summary.append(dict(method=name,cal=mode,calls=CALLS[name],k=k,**pool(rows)))
            print(name,mode,'k, mae, absrel',np.round([k,summary[-1]['mae'],summary[-1]['absrel']],6))
        for omit in range(4):
            k=np.exp(np.delete(logs[:,j],omit).mean())
            per=[np.mean(np.abs(k*p[j]-z)) for _,z,p in val]
            folds.append(dict(method=name,omit=f'T{omit+1}',k=k,mae=np.mean(per),
                              **{f'V{i+1}':v for i,v in enumerate(per)}))
    write(OUT/'depth8_per_image.csv',details)
    write(OUT/'depth8_summary.csv',summary)
    write(OUT/'depth8_folds.csv',folds)

if __name__=='__main__':
    main()
