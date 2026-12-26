"""[INPUT] 自摄 A/B 原片与六个查询坐标、原始场景的自动纸高、固定 YOLO26n-depth 权重。
[OUTPUT] photometric.csv 保存五种成像条件下逐尺度读数、跨图拟合系数和六点误差。
[POS] 先用 antialias 原有两种配置推理，始终用另一幅原片定标。完成所有预测后才读取卷尺。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from antialias import (BANDS, SIZES, create_model, fit, observed, prefilter, read_xy,
                       source_heights)
from auto_paper import VARIANTS, perturb
from paper import ROOT, OUT, TAGS, table, write

METHODS={'single':0.,'median5':.1}
# 项目原有的 1280 × 960 查询坐标，可用无测距列的 --positions 表替换。
QUERY=np.array([[[893,540],[399,497],[558,479]],[[1075,552],[693,501],[565,472]]])


def observations(xy):
    model=create_model()
    # Ultralytics 首次初始化 CPU 后端会改写线程数。正式样本前恢复至 4。
    model.predict(np.zeros((64,64,3),np.uint8),imgsz=(640,640),device='cpu',verbose=False)
    torch.set_num_threads(4)
    assert BANDS['single']==(640,) and BANDS['median5']==(576,608,640,672,704)
    assert VARIANTS==('original','dim','bright','jpeg','blur')
    photos=sorted((ROOT/'photos').glob('*.jpg'))[:2]
    assert len(photos)==2
    raw={}
    for i,path in enumerate(photos):
        frame=cv2.imread(str(path))
        assert frame.shape==(3072,4096,3)
        for v in VARIANTS:
            img=perturb(frame,v)
            for method,strength in METHODS.items():
                fields={}
                for size in BANDS[method]:
                    image=prefilter(img,size,strength)
                    fields[size]=np.asarray(observed(model,image,xy[i],size,0,0))
                    assert torch.get_num_threads()==4
                raw['AB'[i],v,method]=fields
            print('已推理','AB'[i],v,flush=True)
    return raw


def aggregate(fields):
    values=np.stack(list(fields.values()))
    assert values.shape in ((1,3),(5,3)) and np.isfinite(values).all() and values.min()>0
    return np.median(values,axis=0)


def predict(xy):
    raw=observations(xy)
    # 每个方向、方法只拟合一次。在全部扰动下保持源照片、检测和系数不变。
    boxes=table(OUT/'auto_detections.csv')
    rows=[]
    for method,strength in METHODS.items():
        coeff={}
        for i,src in enumerate('AB'):
            original=aggregate(raw[src,'original',method])
            reference=source_heights(src,xy[i],boxes)
            a,b=fit(original,reference,'affine')
            assert np.isfinite([a,b]).all() and a>0
            coeff[src]=a,b
        for v in VARIANTS:
            for i,dst in enumerate('AB'):
                src='BA'[i]
                a,b=coeff[src]
                fields=raw[dst,v,method]
                readings=aggregate(fields)
                for j,reading in enumerate(readings):
                    detail={f'raw{s}_m':fields[s][j] if s in fields else '' for s in SIZES}
                    x,y=xy[i,j]
                    rows.append(dict(method=method,blur=strength,variant=v,calls=len(fields),
                                     source=src,target=dst+str(j+1),x=x,y=y,**detail,
                                     raw_m=reading,a=a,b=b,pred_m=a*reading+b))
    assert len(rows)==60
    return rows


def verify_original(rows):
    known=table(OUT/'filter_pred.csv')
    diffs=[]
    for r in rows:
        if r['variant']!='original':
            continue
        dst,j=r['target']
        prev,=[s for s in known if s['target']==dst and s['source']==r['source']
               and s['method']==r['method'] and float(s['blur'])==r['blur']
               and int(s['dx'])==int(s['dy'])==0]
        diffs.append(abs(float(prev['p'+j])-r['pred_m']))
    assert len(diffs)==12 and max(diffs)<=1.e-4
    print('原图两种配置共 12 点，和原记录最大差值（米）',max(diffs),flush=True)


def score(rows,out):
    truth=table('measurements.csv')
    assert [t['scene']+t['id'] for t in truth]==TAGS
    labels={t['scene']+t['id']:t for t in truth}
    for r in rows:
        point=labels[r['target']]
        assert (r['x'],r['y'])==(int(point['x']),int(point['y']))
        z=float(point['meters'])
        r.update(true_m=z,abs_m=abs(r['pred_m']-z))
    for v in VARIANTS:
        errors=[]
        for method in METHODS:
            items=[r for r in rows if r['variant']==v and r['method']==method]
            assert [r['target'] for r in items]==TAGS
            e=np.array([r['abs_m'] for r in items])
            errors.append(e)
            print(v,method,'MAE、最大误差（厘米）',round(100*e.mean(),3),round(100*e.max(),3),TAGS[e.argmax()])
        print('五尺度胜出点数',int((errors[1]<errors[0]).sum()))
    out.mkdir(exist_ok=True,parents=True)
    write(out/'photometric.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='源图不变，只对待测图施加规定的四种成像变化。')
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--positions',type=Path,help='仅含 scene,id,x,y 的坐标表')
    args=parser.parse_args()
    xy=read_xy(args.positions.resolve()) if args.positions else QUERY
    rows=predict(xy)
    verify_original(rows)
    score(rows,args.out)
