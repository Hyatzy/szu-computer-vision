"""[INPUT] 场景 C 的两条玻璃长边、奇数帧远景匹配与 A4 图像轮廓。
[OUTPUT] 联合内参、直边留出偏差、无卷尺估计、跨图网络校准与敏感性。
[POS] 参数估计与测距评分分开。只在 score 函数中引入距离标签。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import cv2
import numpy as np
from scipy.optimize import least_squares
from selfcal import ROOT, OUT, CENTER, write, load_pairs, test, residual
from paper import (NOMINAL, TAGS, undistort, robust_line, camera, fit_geometry,
                   locate, table, vals, records, one_anchor, other_scene)
from phone_transfer import scale_maps, transfer


def samples():
    # 只在照片的可见直边区内，沿水平方向寻找从亮到暗的梯度峰值。
    im=cv2.imread(str(sorted((ROOT/'photos').glob('*.jpg'))[-1]),cv2.IMREAD_GRAYSCALE)
    assert im.shape==(4096,3072)
    for a,b in [(28.,139.),(913.,876.)]:
        y=np.arange(20,1001,2)
        seed=a+y/1280*(b-a)
        u=np.arange(-6,6,.25)
        x=seed[:,None]+u[None]
        pts=np.stack([x,y[:,None]+np.zeros_like(x)],axis=-1)
        pix=cv2.remap(im,((pts+.5)*3.2-.5).astype('f'),None,cv2.INTER_LINEAR).astype(float)
        blur=cv2.GaussianBlur(pix,(7,3),1.5)
        grad=blur[:,:-2]-blur[:,2:]
        ii=np.arange(len(y))
        j=1+grad[:,1:-1].argmax(axis=1)
        f,g,h=[grad[ii,j+i] for i in (-1,0,1)]
        dx=np.clip(.5*(f-h)/np.minimum(f+h-2*g,-1e-8),-.5,.5)
        yield np.column_stack([x[ii,j+1]+dx*.25,y])


def orientations(points):
    # 竖拍文件已转正，缺少传感器方向标签。对两个可能的旋转方向等权。
    return (np.stack([points[:,1],959-points[:,0]],1),
            np.stack([1279-points[:,1],points[:,0]],1))


def deviation(pts,theta):
    xy=undistort(pts,theta)
    line,_=robust_line(xy[::2],np.ones(len(xy[::2])))
    return xy@line[:2]+line[2]


def offsets(theta,lines):
    return np.array([[deviation(p,theta) for p in orientations(x)] for x in lines])


def estimate(train,lines,weight=1.,orientation=None):
    # 连续采样点交替拟合与检查。只将拟合行的有符号距离传入优化器。
    def cost(t):
        diffs=[residual(p,t).ravel() for p in train.values()]
        line=offsets(t,lines)
        chosen=line[:,orientation] if orientation is not None else line/np.sqrt(2)
        return np.concatenate(diffs+[chosen[...,::2].ravel()*weight])
    opt=least_squares(cost,camera(),bounds=([740,-.15,-.18,-40,-40],[1250,.15,.18,40,40]),
                      loss='soft_l1',f_scale=.55,x_scale='jac')
    assert opt.success
    return opt.x


def configs(train,lines):
    yield 'exif',NOMINAL
    yield 'far',camera()
    yield 'joint',estimate(train,lines)
    for name,w in [('half',.5),('double',2.),('quad',4.)]:
        yield name,estimate(train,lines,w)
    for i in range(2):
        yield f'orientation_{i}',estimate(train,lines,orientation=i)
        yield f'line_{i}',estimate(train,lines[i:i+1])
    for frame in range(1,10,2):
        subset={k:v for k,v in train.items() if frame not in k}
        yield f'drop_{frame}',estimate(subset,lines)


def predict():
    pairs=load_pairs()
    train={k:v for k,v in pairs.items() if k[0]%2}
    val={k:v for k,v in pairs.items() if not k[0]%2}
    lines=list(samples())
    assert len(lines)==2 and all(p.shape==(491,2) for p in lines)
    edges=[{18:a,9:b} for a,b in zip(locate(18),locate(9))]
    cams=[];predictions=[];tracks=[]
    for name,theta in configs(train,lines):
        hold=test(val,theta,True)
        deviations=offsets(theta,lines)
        check=abs(deviations[:,:,1::2])
        f,k1,k2,cx,cy=theta
        cams.append(dict(model=name,f_px=f,k1=k1,k2=k2,cx=cx+CENTER[0],cy=cy+CENTER[1],
                         **hold,line_p50=np.median(check),line_p90=np.quantile(check,.9),
                         left_p50=np.median(check[0]),right_p50=np.median(check[1])))
        if name in ('exif','far','joint'):
            for side,(points,errors) in enumerate(zip(lines,deviations)):
                for i,(x,y) in enumerate(points):
                    tracks.append(dict(model=name,side=side,idx=i,x=x,y=y,holdout=i%2,
                                       residual0=errors[0,i],residual1=errors[1,i]))
        _,detail,_=fit_geometry(edges,theta,'gate')
        predictions.extend(dict(model=name,**r) for r in detail)
    write(OUT/'joint_cameras.csv',cams)
    write(OUT/'joint_lines.csv',tracks)
    write(OUT/'joint_estimates.csv',predictions)
    print('相机与纸面预测已保存，未读入卷尺距离。',flush=True)


def score():
    _,labels,_=records()
    z=np.array([float(r['meters']) for r in labels]).reshape(2,3)
    raw=[r for r in table(OUT/'shift_raw.csv') if r['kernel']=='linear']
    readings=np.array([[float(r[k]) for k in ('p1','p2','p3')] for r in raw]).reshape(2,9,3)
    assert raw[0]['dx']==raw[0]['dy']=='0'
    data=table(OUT/'joint_estimates.csv')
    stats=[];outputs=[]
    for mode in dict.fromkeys(r['model'] for r in data):
        part=[r for r in data if r['model']==mode]
        assert [m['point'] for m in part]==TAGS
        pnp=vals(part,'pnp_z').astype(float)
        distance=vals(part,'height_z').astype(float)
        height=vals(part,'height_px').astype(float)
        coeff=scale_maps(readings[:,0],pnp,'affine')
        transfer_grid=readings*coeff[:,0,None,None]+coeff[:,1,None,None]
        stress=np.abs(transfer_grid-z[:,None,:]).mean((0,2))
        cases=dict(pose=pnp,front=distance,anchor=one_anchor(height,z)[:,0,:],
                   scale=other_scene(height,z),network=transfer_grid[:,0])
        for method,pred in cases.items():
            mask=np.ones_like(z,dtype=bool)
            if method=='anchor':
                mask[:,0]=False
            err=abs(pred-z)
            stats.append(dict(model=mode,method=method,n=mask.sum(),mae_m=err[mask].mean(),
                absrel=(err[mask]/z[mask]).mean(),maximum_m=err[mask].max(),
                A=err[0,mask[0]].mean(),B=err[1,mask[1]].mean(),
                shift_mean=stress.mean() if method=='network' else '',
                shift_max=stress.max() if method=='network' else ''))
            for i,j in np.argwhere(mask):
                outputs.append(dict(model=mode,method=method,target=TAGS[i*3+j],pred_m=pred[i,j],
                    true_m=z[i,j],abs_m=err[i,j],slope=coeff[i,0] if method=='network' else '',
                    offset=coeff[i,1] if method=='network' else ''))
        print(mode,'MAE（厘米）',np.round([r['mae_m']*100 for r in stats[-len(cases):]],3))
    write(OUT/'joint_scores.csv',stats)
    write(OUT/'joint_points.csv',outputs)


if __name__=='__main__':
    opts=argparse.ArgumentParser(description='只用远景和玻璃直边拟合相机，并在两组 A4 纸上测距')
    opts.add_argument('--predict-only',action='store_true',help='不读取实测距离和网络读数')
    args=opts.parse_args()
    predict()
    if not args.predict_only:
        score()
