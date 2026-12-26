"""[INPUT] 原图、粗角点和联合内参，评分时读卷尺与固定网络预测。
[OUTPUT] 纸色约束、原有梯度法的配对扰动试验和未扰动的逐点数值。
[POS] 固定相机，对搜索起点加噪声。估计阶段与距离评分阶段分离。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import cv2
import numpy as np
from selfcal import ROOT, OUT, CENTER, write
from paper import (TAGS, table, records, markers, pose, refine, choose, intersections,
                   dimensions, one_anchor)
from phone_transfer import scale_maps

SEED=61226
METHODS=('gradient','color')
JITTER=(0,2,4)
COUNT=1000


def color_edges(image,start,end,radius=18,count=110):
    # 由粗边向纸面内侧的单位向量，估计内侧与外侧像素到纸面颜色的距离。
    tangent=(end-start)/np.linalg.norm(end-start)
    inward=np.array([-tangent[1],tangent[0]])
    anchors=start+(end-start)*np.linspace(.085,.915,count)[:,None]
    dist=np.arange(-radius-6,radius+14)
    uv=anchors[:,None,:]+inward*dist[None,:,None]
    values=cv2.remap(image,uv.astype('float32'),None,cv2.INTER_LINEAR).astype(float)
    blur=cv2.GaussianBlur(values,(7,5),1.1)
    paper=np.median(blur[:,-8:],axis=1)
    gradient=np.linalg.norm(blur[:,7:-5]-blur[:,5:-7],axis=2)
    dif=np.linalg.norm(blur-paper[:,None],axis=2)
    inner=(dif[:,9:-3]+dif[:,11:-1]+dif[:,8:-4])/3
    outer=np.maximum(dif[:,4:-8],dif[:,3:-9])
    # 边缘内侧应更接近纸面本色。抑制纸箱边框和窗帘的强梯度。
    score=gradient*(.1+.9*np.clip((outer-inner+2)/(outer+3),0,1))/(1+(inner/16)**2)
    score*=np.exp(-.5*(dist[6:-6]/(radius*.82))**2)
    score=score[:,:2*radius+1]
    cols=1+score[:,1:-1].argmax(axis=1)
    mid=np.arange(count)
    a,b,c=[score[mid,cols+pos] for pos in (-1,0,1)]
    delta=np.clip(.5*(a-c)/np.minimum(a-2*b+c,-1e-8),-.5,.5)
    along=cols-radius+delta
    return anchors+inward*along[:,None],b
def color_refine(im,q):
    uv=(q+.5)*3.2-.5
    sets=[]
    for a,b in zip(uv,np.roll(uv,-1,axis=0)):
        x,score=color_edges(im,a,b)
        sets.append(((x+.5)/3.2-.5,score))
    return sets


def calibration():
    r=next(r for r in table(OUT/'joint_cameras.csv') if r['model']=='joint')
    t=np.array([float(r[k]) for k in ('f_px','k1','k2','cx','cy')])
    t[3:]-=CENTER
    return t


def estimate_trial(images,xy,theta):
    out=np.empty((2,6,4))
    for i,q in enumerate(xy):
        im=images[i//3]
        narrow={r:refine(im,q,r) for r in (18,9)}
        gradient=narrow[choose(narrow,theta)]
        color=color_refine(im,q)
        for j,edges in enumerate((gradient,color)):
            quad,_=intersections(edges,theta)
            value,res,tilt,_=pose(theta,quad)
            height=dimensions(quad)[1]
            out[j,i]=value,height,res,tilt
    return out


def estimate():
    cv2.setNumThreads(1)
    theta=calibration()
    images=[cv2.imread(str(f)) for f in sorted((ROOT/'photos').glob('*.jpg'))[:2]]
    orig=markers()
    noise=np.random.default_rng(SEED).uniform(-1,1,(COUNT,)+orig.shape)
    collections={}
    for radius in JITTER:
        trials=[]
        for i,delta in enumerate(noise[:COUNT if radius else 1],1):
            trials.append(estimate_trial(images,orig+delta*radius,theta))
            if i==1 or i%200==0:
                print('扰动半径',radius,'像素，已完成',i,flush=True)
        collections[f'r{radius}']=np.stack(trials)
    np.savez_compressed(OUT/'edge_trials.npz',**collections)


def evaluate():
    truth=np.array([float(r['meters']) for r in records()[1]]).reshape(2,3)
    raw=[r for r in table(OUT/'shift_raw.csv') if r['kernel']=='linear']
    readings=np.array([[float(r[k]) for k in ('p1','p2','p3')] for r in raw]).reshape(2,9,3)
    theta=calibration()
    summaries=[];points=[];network=[];angles=[]
    with np.load(OUT/'edge_trials.npz',allow_pickle=False) as archive:
        for radius in JITTER:
            trials=archive[f'r{radius}']
            assert trials.shape==(COUNT if radius else 1,2,6,4)
            assert np.isfinite(trials).all() and trials[:,:,:,:2].min()>0
            for j,method in enumerate(METHODS):
                q=trials[:,j]
                pnp=q[:,:,0].reshape(-1,2,3)
                height=q[:,:,1].reshape(-1,2,3)
                front=.297*theta[0]/height
                anchor=height[:,:,:1]*truth[None,:,:1]/height[:,:,1:]
                for key,values in [('pose',pnp),('front',front),('anchor',anchor)]:
                    ref=truth[:,1:] if key=='anchor' else truth
                    per=np.abs(values-ref)
                    mae=per.mean((1,2))
                    row=dict(method=method,radius=radius,estimator=key,repeat=len(mae),targets=ref.size,
                             mean=mae.mean(),p50=np.median(mae),p95=np.quantile(mae,.95),
                             maximum=mae.max(),std=mae.std(),max_point=per.max())
                    summaries.append(row)
                    print(method,radius,key,'中位与 P95（厘米）',
                          np.round([100*row['p50'],100*row['p95']],3))
                    if radius:
                        continue
                    for i in range(2):
                        for k in range(ref.shape[1]):
                            tag=TAGS[3*i+k+(key=='anchor')]
                            points.append(dict(method=method,estimator=key,target=tag,
                                pred_m=values[0,i,k],true_m=ref[i,k],abs_m=per[0,i,k]))
                if radius:
                    continue
                for i,tag in enumerate(TAGS):
                    angles.append(dict(method=method,target=tag,height=q[0,i,1],tilt=q[0,i,3],
                                       reproj=q[0,i,2]))
                coeff=scale_maps(readings[:,0],pnp[0],'affine')
                grid=readings*coeff[:,0,None,None]+coeff[:,1,None,None]
                errors=np.abs(grid-truth[:,None,:]).mean((0,2))
                for i,err in enumerate(errors):
                    network.append(dict(method=method,dx=raw[i]['dx'],dy=raw[i]['dy'],mae_m=err,
                                        **dict(zip(TAGS,grid[:,i].ravel()))))
    write(OUT/'edge_summary.csv',summaries)
    write(OUT/'edge_points.csv',points)
    write(OUT/'edge_quality.csv',angles)
    write(OUT/'edge_network.csv',network)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='同一批角点扰动下的两种纸边搜索')
    p.add_argument('--stage',choices=('all','predict','score'),default='all')
    args=p.parse_args()
    if args.stage!='score':
        estimate()
    if args.stage!='predict':
        evaluate()
