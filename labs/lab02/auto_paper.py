"""[INPUT] 手机 RGB 原片及联合内参。预测不依赖卷尺、手工测点和纸面初始角点。
[OUTPUT] 自动检测框、纸面深度、按包含关系匹配的误差和光度扰动检验。
[POS] 先定位笔迹，再定位完整 A4。评分时才把纸面与实测表关联。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import json
from itertools import product
from pathlib import Path
import cv2
import numpy as np
from selfcal import ROOT, OUT, write
from paper import dimensions, intersections, pose, table
from stability import calibration, color_edges

SCALE=4096/1280
VARIANTS=('original','dim','bright','jpeg','blur')
CORNERS=[f'{axis}{i}' for i in range(4) for axis in ('x','y')]


def perturb(im,mode):
    if mode=='original':
        return im
    if mode in ('dim','bright'):
        return cv2.convertScaleAbs(im,alpha=.8 if mode=='dim' else 1.2)
    if mode=='jpeg':
        ok,data=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,70])
        assert ok
        return cv2.imdecode(data,cv2.IMREAD_COLOR)
    if mode=='blur':
        return cv2.GaussianBlur(im,(13,13),2.)
    raise ValueError(mode)


def ink(bgr):
    # 筛选四周亮度平稳的深色连通域。只用笔迹的外形，不识别数字或按数字推断距离。
    gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    high=float(np.percentile(gray,95))
    dark=(gray<.4*high).astype('uint8')
    _,labels,stats,_=cv2.connectedComponentsWithStats(dark)
    for label,(x,y,w,h,area) in enumerate(stats[1:],1):
        if not (18<=h<=320 and .36*h<w<1.1*h and .1<area/(w*h)<.73):
            continue
        pad=round(.15*h)
        x0,y0=x-pad,y-pad
        x1,y1=x+w+pad,y+h+pad
        if min(x0,y0)<0 or x1>=gray.shape[1] or y1>=gray.shape[0]:
            continue
        other=gray[y0:y1,x0:x1][labels[y0:y1,x0:x1]!=label]
        if np.quantile(other,.15)<.55*high or np.std(other)>.1*high:
            continue
        yield (float(x+(w-1)/2),float(y+(h-1)/2),int(h))


def profile(bgr,center,stroke,direction):
    # 在垂直于射线的一组平行线上采样，取颜色变化的中位数。
    d=np.array(direction)
    extent=.72 if d[0] else 1.
    along=np.arange(round(stroke*1.94*extent))
    across=np.linspace(-.5,.5,59)*stroke/extent
    uv=center+d*along[:,None,None]+d[::-1]*across[None,:,None]
    strip=cv2.remap(bgr,uv.astype('float32'),None,cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE).astype('float32')
    smooth=cv2.GaussianBlur(strip,(3,3),.65)
    surface=np.median(smooth[round(stroke*.55*extent):round(stroke*.72*extent)],axis=0)
    deviation=np.linalg.norm(smooth-surface,axis=2)
    gradient=np.linalg.norm(smooth[2:]-smooth[:-2],axis=2)
    scores=np.zeros(len(along))
    scores[1:-1]=np.median(gradient/(1+(deviation[:-2]/35)**2),axis=1)
    scores[:round(stroke*.66*extent)]=0
    # 越过第一条强边后，抑制百叶窗和反光造成的重复峰值。
    previous=np.maximum.accumulate(np.r_[np.zeros(3),scores[:-3]])
    return scores/(1+previous/8)


def peaks(s):
    idx=np.flatnonzero((s[1:-1]>s[:-2])&(s[1:-1]>=s[2:])&(s[1:-1]>3))+1
    return sorted(idx,key=lambda i:-s[i])[:16]


def rough_box(bgr,seed):
    x,y,h=seed
    profiles=[profile(bgr,[x,y],h,d) for d in [(0,-1),(1,0),(0,1),(-1,0)]]
    candidates=np.array(list(product(*map(peaks,profiles))))
    if not len(candidates):
        return None
    t,r,b,l=candidates.T
    strength=np.stack([s[i] for s,i in zip(profiles,candidates.T)])
    ratio=np.log((r+l)/((t+b)*210/297))
    # 四边支持度相近时，优先选择接近标准纵横比且笔迹居中的候选。
    cost=.5*((ratio/.055)**2+((t-b)/(.175*(t+b)))**2+((l-r)/(.22*(l+r)))**2)
    pick=np.argmin(cost-np.log1p(strength/10).sum(axis=0))
    if abs(ratio[pick])>.15:
        return None
    t,r,b,l=candidates[pick]
    return np.array([[x-l,y-t],[x+r,y-t],[x+r,y+b],[x-l,y+b]])


def refine(im,box,radius):
    uv=(box+.5)*SCALE-.5
    samples=[]
    for start,end in zip(uv,np.roll(uv,-1,axis=0)):
        xy,weight=color_edges(im,start,end,radius)
        samples.append(((xy+.5)/SCALE-.5,weight))
    return samples


def detect(im,theta):
    # 标定只对同镜头、原画幅、同方向有效。C 仅检查有无误检。
    h,w=im.shape[:2]
    if (h,w) not in ((3072,4096),(4096,3072)):
        raise ValueError('本机内参要求 4096×3072 手机原图')
    small=cv2.resize(im,(round(w/SCALE),round(h/SCALE)),interpolation=cv2.INTER_AREA)
    found=[]
    for seed in ink(small):
        q=rough_box(small,seed)
        if q is None:
            continue
        samples=refine(im,q,max(22,int((q[2,1]-q[1,1])*.1)))
        q1,_=intersections(samples)
        if not np.isfinite(q1).all() or np.max(np.abs(q1-q))>.22*(q[2,1]-q[1,1]):
            continue
        fine=refine(im,q1,18)
        raw,_=intersections(fine)
        if not np.isfinite(raw).all() or not cv2.isContourConvex(raw.astype('float32')):
            continue
        item=dict(ink_x=seed[0],ink_y=seed[1],ink_h=seed[2],**dict(zip(CORNERS,raw.flatten().tolist())))
        if w>h:
            quad,_=intersections(fine,theta)
            z,err,tilt,_=pose(theta,quad)
            height=dimensions(quad)[1]
            item.update(height_px=float(height),front_m=float(.297*theta[0]/height),
                        pose_m=float(z),reprojection_px=float(err),tilt_deg=float(tilt))
        else:
            item.update(height_px='',front_m='',pose_m='',reprojection_px='',tilt_deg='')
        found.append(item)
    return found


def predict():
    rows=[];counts=[]
    files=sorted((ROOT/'photos').glob('*.jpg'))
    assert len(files)==3
    theta=calibration()
    for group,file in zip('ABC',files):
        image=cv2.imread(str(file))
        for variant in VARIANTS:
            found=detect(perturb(image,variant),theta)
            counts.append(dict(scene=group,variant=variant,n=len(found)))
            rows.extend(dict(scene=group,variant=variant,box=number,**box)
                        for number,box in enumerate(found,1))
    write(OUT/'auto_detections.csv',rows)
    write(OUT/'auto_counts.csv',counts)


def quad(row):
    return np.array([float(row[k]) for k in CORNERS],np.float32).reshape(4,2)


def score():
    # 一张纸须恰好包含一个测点。重叠框若争用同一点，不从中挑选误差较低者。
    detections=table(OUT/'auto_detections.csv')
    counts=table(OUT/'auto_counts.csv')
    truth=table('measurements.csv')
    details=[];summary=[]
    for mode in VARIANTS:
        rows=[r for r in detections if r['variant']==mode]
        for s in 'ABC':
            count=next(r for r in counts if r['variant']==mode and r['scene']==s)
            assert int(count['n'])==sum(r['scene']==s for r in rows)
        pairs=[]
        for box in rows:
            pts=[p for p in truth if box['scene']==p['scene'] and
                 cv2.pointPolygonTest(quad(box),(float(p['x']),float(p['y'])),False)>0]
            if len(pts)==1:
                pairs.append((box,pts[0]))
        matched=[]
        for box,p in pairs:
            if sum(other==p for _,other in pairs)!=1:
                continue
            ref=float(p['meters'])
            front=float(box['front_m'])
            pnp=float(box['pose_m'])
            matched.append(dict(variant=mode,target=p['scene']+p['id'],box=box['box'],true_m=ref,
                                front_m=front,pose_m=pnp,abs_front_m=abs(front-ref),abs_pose_m=abs(pnp-ref)))
        details.extend(sorted(matched,key=lambda d:d['target']))
        result=dict(variant=mode,targets=len(truth),found=len(rows),matched=len(matched),
                    extra=len(rows)-len(matched),negative_C=sum(r['scene']=='C' for r in rows))
        for method in ('front','pose'):
            errors=[r['abs_'+method+'_m'] for r in matched]
            result[method+'_mae']=float(np.mean(errors)) if errors else ''
            result[method+'_max']=max(errors,default='')
        summary.append(result)
        print(result)
    write(OUT/'auto_points.csv',details)
    write(OUT/'auto_scores.csv',summary)


def main():
    parser=argparse.ArgumentParser(description='整图定位带单个深色数字的竖版白色 A4')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--predict-only',action='store_true')
    mode.add_argument('--score-only',action='store_true')
    mode.add_argument('--input',type=Path,help='同镜头横拍、未缩放的单张图片，输出 JSON')
    args=parser.parse_args()
    cv2.setNumThreads(1)
    if args.input:
        image=cv2.imread(str(args.input))
        if image is None or image.shape[:2]!=(3072,4096):
            parser.error('请输入 4096×3072 横拍原图')
        print(json.dumps(detect(image,calibration()),ensure_ascii=False,indent=2))
        return
    if not args.score_only:
        predict()
    if not args.predict_only:
        score()


if __name__=='__main__':
    main()
