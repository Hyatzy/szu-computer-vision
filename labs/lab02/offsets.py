"""[INPUT] 原始自摄照片、粗测点位置、纸色约束下的 A4 距离与固定的 640 网络。
[OUTPUT] 81 种相位的实际读数，移动中心时单次和多次推理的误差对照。
[POS] 在未平移的源图上定标。只移动目标图，同步平移目标取样位置。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from itertools import product
from pathlib import Path
import argparse
import cv2
import numpy as np
from paper import ROOT, OUT, TAGS, records, table, write
from shift_test import predict_xy
from phone_transfer import create_model, scale_maps


def square(radius):
    return list(product(range(-radius,radius+1),repeat=2))


CROSS=[(0,0),(-1,0),(1,0),(0,-1),(0,1)]
KERNELS={'single':square(0),'cross5':CROSS,'avg9':square(1),'median9':square(1),
         'gaussian9':square(1),'avg25':square(2),'median25':square(2)}


def sweep():
    net=create_model()
    data=[]
    for i,path in enumerate(sorted((ROOT/'photos').glob('*.jpg'))[:2]):
        im=cv2.imread(str(path))
        xy=np.array([[int(r['x']),int(r['y'])] for r in records()[1][i*3:i*3+3]])
        for dx,dy in square(4):
            shifted=cv2.warpAffine(im,np.array([[1.,0,dx],[0.,1.,dy]]),(4096,3072),
                                 flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)
            val=predict_xy(net,shifted,xy,cv2.INTER_LINEAR,dx,dy)
            data.append(dict(scene='AB'[i],dx=dx,dy=dy,p1=val[0],p2=val[1],p3=val[2]))
    write(OUT/'offset_raw.csv',data)


def read_rows(rows):
    return {(r['scene'],int(r['dx']),int(r['dy'])):np.array([float(r[k]) for k in ('p1','p2','p3')])
            for r in rows}


def combine(lookup,x,y,method):
    shifts=KERNELS[method]
    v=np.array([[lookup[(sc,x+du,y+dv)] for sc in 'AB'] for du,dv in shifts])
    if method.startswith('median'):
        return np.median(v,axis=0)
    w=np.array([2.**(-abs(du)-abs(dv)) for du,dv in shifts]) if method=='gaussian9' else None
    return np.average(v,axis=0,weights=w)


def score():
    raw=read_rows(table(OUT/'offset_raw.csv'))
    assert len(raw)==162
    old=read_rows([r for r in table(OUT/'shift_raw.csv') if r['kernel']=='linear'])
    for key,a in old.items():
        np.testing.assert_allclose(a,raw[key],rtol=2.e-4)
    labels=np.array([float(r['meters']) for r in records()[1]]).reshape(2,3)
    summary=[];detail=[]
    for estimate in ('pose','front'):
        subset=[r for r in table(OUT/'edge_points.csv') if r['method']=='color' and r['estimator']==estimate]
        assert [r['target'] for r in subset]==TAGS
        reference=np.array([float(r['pred_m']) for r in subset]).reshape(2,3)
        for method,offsets in KERNELS.items():
            base=combine(raw,0,0,method)
            ab=scale_maps(base,reference,'affine')
            errors={}
            for dx,dy in square(2):
                shifted=combine(raw,dx,dy,method)
                p=shifted*ab[:,0,None]+ab[:,1,None]
                errors[dx,dy]=abs(p-labels).mean()
                detail.append(dict(estimate=estimate,method=method,dx=dx,dy=dy,mae_m=errors[dx,dy],
                                   **dict(zip(TAGS,p.ravel()))))
            small=np.array([errors[s] for s in square(1)])
            large=np.array(list(errors.values()))
            row=dict(estimate=estimate,method=method,calls=len(offsets),original=errors[0,0],
                mean9=small.mean(),max9=small.max(),mean25=large.mean(),max25=large.max())
            summary.append(row)
            print(estimate,method,'原始、九组平均、25 组平均与最大值（cm）',
                  np.round(np.array([errors[0,0],small.mean(),large.mean(),large.max()])*100,3))
    write(OUT/'offset_scores.csv',summary)
    write(OUT/'offset_points.csv',detail)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='640 网络跨场景标定的像素平移检验')
    parser.add_argument('--score-only',action='store_true')
    if not parser.parse_args().score_only:
        sweep()
    score()
