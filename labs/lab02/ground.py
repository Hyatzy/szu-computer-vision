"""[INPUT] 自摄 A、B 背景，联合相机内参，auto_paper 给出的纸面检测和参照深度。
[OUTPUT] 背景重力方向、留一脚点预测、上下偏移敏感性与独立评分表。
[POS] 每次用另外两张 A4 确定支承面，目标测距只接收一个脚点。仅评分读取卷尺。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse

import cv2
import numpy as np
from scipy.optimize import least_squares
from auto_paper import VARIANTS, perturb, quad
from paper import table, undistort
from selfcal import ROOT, OUT, CENTER, write
from stability import calibration

DEST=OUT
SHIFTS=(0.,-.5,.5,-1.,1.,-2.,2.)
MODES=('level','vertical')


def background(top,theta):
    # 只输入图像上三分之一。端点消畸后，在线段之间拟合共同的竖直消失方向。
    assert top.shape==(1024,4096,3)
    reduced=cv2.resize(top,(1280,320),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(reduced,cv2.COLOR_BGR2GRAY)
    lines=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        raise ValueError('背景中找不到线段')
    seg=lines.reshape(-1,2,2).astype(float)
    dx,dy=(seg[:,1]-seg[:,0]).T
    kept=seg[(np.hypot(dx,dy)>=60)&(np.abs(dx)<=np.tan(np.deg2rad(12))*np.abs(dy))]
    if len(kept)<3:
        raise ValueError('近竖直长线段不足三条')
    pts=undistort(kept.reshape(-1,2),theta).reshape(-1,2,2)
    dx,dy=(pts[:,1]-pts[:,0]).T
    m=dx/dy
    x,y=((pts.mean(1)-CENTER-theta[3:])/theta[0]).T
    offset=x-m*y
    # 归一化图像直线 x=m*y+t，世界竖直方向在相机系写成 (r,1,q)。
    # 共点条件为 r=m+t*q。按线段的像素跨度衡量垂直偏差。
    if np.ptp(offset)<.1:
        raise ValueError('背景线段过于集中，无法稳定地估计横滚')
    def residual(v):
        return (v[0]-m-offset*v[1])*np.abs(dy)/np.hypot(1,m)
    fit=least_squares(residual,[np.median(m),0.],loss='soft_l1',f_scale=1.)
    assert fit.success
    r,q=fit.x
    return dict(lines=len(m),k=-r,roll_deg=np.rad2deg(np.arctan(-r)),vertical_z_over_y=q,
                median_resid_px=np.median(np.abs(fit.fun)),span=np.ptp(offset))


def foot(row):
    # 先在原始畸变像素坐标中取下边中点，之后消畸。落脚点来自轮廓，未人工量高。
    return np.array([.5*(float(row[axis+'2'])+float(row[axis+'3'])) for axis in 'xy'])


def fit_plane(ref_feet,ref_depths,k,theta):
    uv=undistort(np.asarray(ref_feet),theta)
    s=uv[:,1]-k*uv[:,0]
    if len(s)!=2 or abs(s[0]-s[1])<1.e-6:
        raise ValueError('需要两个投影位置独立的参照点')
    z=np.asarray(ref_depths)
    assert z.shape==(2,) and np.isfinite(z).all() and np.min(z)>0
    a=(1/z[1]-1/z[0])/(s[1]-s[0])
    b=1/z[0]-a*s[0]
    return a,b,k


def estimate(target_pixel,plane,theta):
    # 目标唯一输入为单点二维坐标。此函数不读取文件或框编号。
    assert target_pixel.shape==(2,)
    u,v=undistort(target_pixel[None],theta)[0]
    a,b,k=plane
    inv=a*(v-k*u)+b
    if not np.isfinite(inv) or inv<=0:
        raise ValueError('目标不在可测的正深度范围内')
    return 1/inv


def leave_one(rows,k,theta):
    assert len(rows)==3 and len({r['box'] for r in rows})==3
    for target in rows:
        refs=[r for r in rows if r['box']!=target['box']]
        plane=fit_plane([foot(r) for r in refs],[float(r['front_m']) for r in refs],k,theta)
        xy=foot(target)
        original=estimate(xy,plane,theta)
        for dy in SHIFTS:
            z=estimate(xy+[0.,dy],plane,theta)
            yield dict(box=target['box'],ref1=refs[0]['box'],ref2=refs[1]['box'],
                       x_raw=xy[0],y_raw=xy[1],dy=dy,a=plane[0],b=plane[1],k=k,
                       pred_m=z,shift_m=z-original)


def predict():
    theta=calibration()
    detections=table(OUT/'auto_detections.csv')
    directions=[]
    predictions=[]
    photos=sorted((ROOT/'photos').glob('*.jpg'))[:2]
    assert len(photos)==2
    for scene,path in zip('AB',photos):
        im=cv2.imread(str(path))
        assert im.shape==(3072,4096,3)
        for mode in VARIANTS:
            rows=[r for r in detections if r['scene']==scene and r['variant']==mode]
            direction=background(perturb(im,mode)[:1024],theta)
            directions.append(dict(scene=scene,variant=mode,**direction))
            for name,k in zip(MODES,(0.,direction['k'])):
                predictions.extend(dict(scene=scene,variant=mode,method=name,**data)
                                   for data in leave_one(rows,k,theta))
    write(DEST/'ground_lines.csv',directions)
    write(DEST/'ground_predictions.csv',predictions)
    print('预测已完成，背景方向',len(directions),'组，含扰动的留一预测',len(predictions),'条。')


def score():
    labels=table('measurements.csv')
    detections=table(OUT/'auto_detections.csv')
    points=[]
    # 仅评分阶段使用完整轮廓核对纸面与卷尺记录的包含关系。
    matches={}
    for row in detections:
        if row['scene'] not in ('A','B'):
            continue
        assert quad(row)[:,1].min()>320
        inside=[r for r in labels if row['scene']==r['scene'] and
                cv2.pointPolygonTest(quad(row),(float(r['x']),float(r['y'])),False)>0]
        assert len(inside)==1
        matches[row['scene'],row['variant'],row['box']]=inside[0]
    for r in table(DEST/'ground_predictions.csv'):
        assert len({r['box'],r['ref1'],r['ref2']})==3
        label=matches[r['scene'],r['variant'],r['box']]
        truth=float(label['meters'])
        pred=float(r['pred_m'])
        points.append(dict(variant=r['variant'],method=r['method'],target=r['scene']+label['id'],
                           box=r['box'],dy=float(r['dy']),pred_m=pred,true_m=truth,
                           abs_m=abs(pred-truth),shift_m=float(r['shift_m'])))
    summary=[]
    for v in VARIANTS:
        for name in MODES:
            for dy in SHIFTS:
                group=[r for r in points if (r['variant'],r['method'],r['dy'])==(v,name,dy)]
                assert len(group)==len({r['target'] for r in group})==6
                err=np.array([r['abs_m'] for r in group])
                delta=np.abs([r['shift_m'] for r in group])
                ab=[np.mean([r['abs_m'] for r in group if r['target'][0]==s]) for s in 'AB']
                summary.append(dict(variant=v,method=name,dy=dy,n=len(err),mae_m=err.mean(),
                                    max_m=err.max(),A_mae_m=ab[0],B_mae_m=ab[1],
                                    mean_abs_shift_m=delta.mean(),max_abs_shift_m=delta.max()))
                if dy==0:
                    print(v,name,'MAE、A、B（厘米）',np.round(100*np.array([err.mean(),*ab]),3))
    write(DEST/'ground_points.csv',points)
    write(DEST/'ground_summary.csv',summary)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description='两张参照 A4 与留一目标脚点的平面测距')
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--predict-only',action='store_true')
    mode.add_argument('--score-only',action='store_true')
    args=cli.parse_args()
    cv2.setNumThreads(1)
    if not args.score_only:
        predict()
    if not args.predict_only:
        score()
