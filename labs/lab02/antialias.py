"""[INPUT] 原图、查询像素、源图自动检测的纸高与 640 邻近尺寸。
[OUTPUT] 不含卷尺距离的原始读数、仿射校正输出、独立评分与相位漂移。
[POS] 在手机两场景检查预滤波与多尺度融合。无目标尺寸参与仿射拟合。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from itertools import product
from pathlib import Path
import cv2
import numpy as np
from auto_paper import quad
from paper import ROOT, OUT, TAGS, table, write
from phone_transfer import create_model, forward, fit
from offsets import square

SIZES=(576,608,640,672,704)
BLURS=(0.,.1,.2,.4)
BANDS={'single':(640,),'near3':SIZES[1:4],'mean5':SIZES,'median5':SIZES}
COORDS=square(2)


def read_xy(path):
    # 查询只依赖坐标。也可传仅含 scene,id,x,y 列的 CSV。
    rows=table(path)
    assert [r['scene']+r['id'] for r in rows]==TAGS
    return np.array([[int(r['x']),int(r['y'])] for r in rows]).reshape(2,3,2)


def prefilter(image,size,amount):
    if not amount:
        return image
    sy,sx=np.array(image.shape[:2])*amount/size
    return cv2.GaussianBlur(image,(0,0),sigmaX=float(sx),sigmaY=float(sy),
                            borderType=cv2.BORDER_REFLECT_101)


def observed(model,image,xy,size,dx,dy):
    h,w=image.shape[:2]
    # 平移后同步移动读数坐标。图像边界用镜像补齐。
    shifted=cv2.warpAffine(image,np.array([[1.,0,dx],[0.,1.,dy]]),(w,h),
                           flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)
    reduced=cv2.resize(shifted,(size,size),interpolation=cv2.INTER_LINEAR)
    prediction=forward(model,reduced,size,size)
    r,c=np.mgrid[-2:3,-2:3]
    out=[]
    for x,y in xy:
        uv=np.stack([x+c+dx*1279/(w-1),y+r+dy*959/(h-1)],axis=-1)
        values=cv2.remap(prediction,uv.astype('float32'),None,cv2.INTER_LINEAR)
        assert values.min()>0
        out.append(float(np.median(values)))
    return out


def generate(xy):
    model=create_model()
    raw=[]
    for i,path in enumerate(sorted((ROOT/'photos').glob('*.jpg'))[:2]):
        image=cv2.imread(str(path))
        assert image.shape[:2]==(3072,4096)
        for strength,size in product(BLURS,SIZES):
            base=prefilter(image,size,strength)
            for dx,dy in COORDS:
                z=observed(model,base,xy[i],size,dx,dy)
                raw.append(dict(scene='AB'[i],blur=strength,size=size,dx=dx,dy=dy,
                                p1=z[0],p2=z[1],p3=z[2]))
            print('AB'[i],strength,size,'累计前向',len(raw),flush=True)
    write(OUT/'filter_raw.csv',raw)


def source_heights(source,coords,boxes):
    depths=[]
    group=[box for box in boxes if box['scene']==source and box['variant']=='original']
    for x,y in coords:
        box,=[r for r in group if cv2.pointPolygonTest(quad(r),(float(x),float(y)),False)>0]
        depths.append(float(box['front_m']))
    return np.array(depths)


def raw_map():
    rows=table(OUT/'filter_raw.csv')
    data={(r['scene'],float(r['blur']),int(r['size']),int(r['dx']),int(r['dy'])):
           np.array([float(r[k]) for k in ['p1','p2','p3']]) for r in rows}
    assert len(data)==len(rows)==2*len(BLURS)*len(SIZES)*len(COORDS)
    return data


def transfer(xy):
    data=raw_map()
    boxes=table(OUT/'auto_detections.csv')
    predicted=[]
    for i,src in enumerate('AB'):
        dst='BA'[i]
        ref=source_heights(src,xy[i],boxes)
        for strength,(name,sizes) in product(BLURS,BANDS.items()):
            combine=np.median if name=='median5' else np.mean
            def aggregate(scene,dx,dy):
                return combine([data[scene,strength,k,dx,dy] for k in sizes],axis=0)
            a,b=fit(aggregate(src,0,0),ref,'affine')
            assert np.isfinite([a,b]).all() and a>0
            for x,y in COORDS:
                p=aggregate(dst,x,y)*a+b
                predicted.append(dict(source=src,target=dst,blur=strength,method=name,dx=x,dy=y,
                                      a=a,b=b,p1=p[0],p2=p[1],p3=p[2]))
    write(OUT/'filter_pred.csv',predicted)


def score():
    z=np.array([float(r['meters']) for r in table('measurements.csv')])
    pred={(r['target'],float(r['blur']),r['method'],int(r['dx']),int(r['dy'])):
          [float(r[k]) for k in ['p1','p2','p3']] for r in table(OUT/'filter_pred.csv')}
    rows=[]
    for strength,name in product(BLURS,BANDS):
        values=np.array([sum((pred[s,strength,name,x,y] for s in 'AB'),[]) for x,y in COORDS])
        assert np.isfinite(values).all()
        mae=np.abs(values-z).mean(axis=1)
        origin=COORDS.index((0,0))
        if strength==0 and name=='single':
            baseline=mae
        row=dict(blur=strength,method=name,calls=len(BANDS[name]),original=mae[origin],
                 mean25=mae.mean(),max25=mae.max(),improved=int((mae<baseline).sum()),
                 drift=np.std(values,axis=0).mean(),min_depth=values.min(),
                 A=np.abs(values[:,:3]-z[:3]).mean(),B=np.abs(values[:,3:]-z[3:]).mean())
        rows.append(row)
        print(strength,name,'原图、25 位置平均、最差、逐点标准差平均值（cm）',
              np.round([100*row[k] for k in ('original','mean25','max25','drift')],3))
    write(OUT/'filter_scores.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='源图定标。目标图只在移位后的 5×5 窗口取网络预测。')
    p.add_argument('--positions',type=Path,default=ROOT/'measurements.csv')
    q=p.add_mutually_exclusive_group()
    q.add_argument('--predict-only',action='store_true')
    q.add_argument('--score-only',action='store_true')
    args=p.parse_args()
    if not args.score_only:
        points=read_xy(args.positions)
        generate(points)
        transfer(points)
    if not args.predict_only:
        score()
