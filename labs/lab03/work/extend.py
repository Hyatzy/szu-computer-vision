"""[INPUT] Poster 点云、已配准相机、00060 彩色参考图及两张独立检验图。
[OUTPUT] outputs/extend 下的筛选记录、颜色参数、指标和并排图。
[POS] 限定几何，用邻域形状与可见性控制泼溅，单视角拟合每点 RGB。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import os,random
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse import eye
from gsplat.render import project_gaussians, splat
from run_all import (DATA, ROOT, SEED, OPACITY, TARGETS, hstack, load_scene, psnr,
                     undistort_image, observations, save_rgb)
from refine import write, contrast
from scipy.ndimage import gaussian_filter, sobel

OUT=Path(ROOT)/'outputs'/'extend'
OUT.mkdir(exist_ok=True)
model,pts,rgb,views,_,dist,_=load_scene(DATA)
n=len(pts)
neighbors=cKDTree(pts)
near,ids=neighbors.query(pts,k=13)
samp=sorted(random.Random(SEED).sample(range(n),3000))
unit=.6*np.median(cKDTree(pts[samp]).query(pts[samp],k=2)[0][:,1])
sigma=unit*3*np.clip(near[:,1]/np.median(near[:,1]),.5,2.)
sphere=np.eye(3)[None]*sigma[:,None,None]**2
# 12 邻点估计主轴，正则化后让三个特征值之和与球形核一致。
delta=pts[ids[:,1:]]
delta-=delta.mean(1,keepdims=True)
S=np.einsum('nki,nkj->nij',delta,delta)/12
S/=np.maximum(S.trace(axis1=1,axis2=2)[:,None,None]/3,1e-10)
ellipsoid=(.8*S+.2*np.eye(3))*sigma[:,None,None]**2
bg=rgb.mean(0)
sources=[im for im in model['images'].values() if im['name'] not in TARGETS]
pos=np.stack([-im['R'].T@im['t'] for im in sources])

def project(view,cov,k):
    proj=project_gaussians(pts,cov,view)
    ratio=np.minimum(1.,15/np.maximum(proj['radius'],1e-9))
    proj['cov2d']*=ratio[:,None,None]**2
    proj['radius']*=ratio
    if k:
        order=np.argsort(np.linalg.norm(pos+view.R.T@view.t,axis=1))
        hits=np.concatenate([observations(model,sources[i])[0] for i in order[:k]])
        proj['keep']&=np.isin(np.arange(n),hits)
    return proj

def render(name,cov,k,color=rgb,back=bg,record=None):
    v=views[name]
    return splat(project(v,cov,k),color,np.full(n,OPACITY),v.H,v.W,
                 bg=back,contribution=record)[0]

def reference(name):
    return undistort_image(os.path.join(DATA,name),views[name],dist)

def fit(name,ref,k):
    # 几何与透明度不变，像素对颜色的导数为前向合成的 T*alpha。
    v=views[name]
    pieces=[]
    def collect(i,x,y,w):
        r,c=np.nonzero(w>0)
        if len(r):
            pieces.append(((r+y)*v.W+c+x,np.full(len(r),i),w[r,c]))
    base=render(name,ellipsoid,k,record=collect)
    r,c,values=map(np.concatenate,zip(*pieces))
    W=coo_matrix((values,(r,c)),shape=(v.H*v.W,n)).tocsr()
    np.testing.assert_allclose(W@rgb+(1-W.sum(1).A)*bg,base.reshape(-1,3),atol=1e-8)
    target=(ref-base).reshape(-1,3)
    reg=.1
    change=spsolve((W.T@W+reg*eye(n)).tocsc(), W.T@target)
    updated=np.clip(rgb+change,0.,1.)
    np.save(OUT/'colors.npy',updated)
    print('updated points',np.count_nonzero(np.linalg.norm(updated-rgb,axis=1)>1e-9))
    return updated

def metrics(pred,ref):
    x,y=(a@np.array([.299,.587,.114]) for a in [pred,ref])
    def blur(im):return gaussian_filter(im,sigma=1.5,truncate=3.33333)
    u,v=blur(x),blur(y)
    sim=((2*u*v+.01**2)*(2*(blur(x*y)-u*v)+.03**2))/(
        (u*u+v*v+.01**2)*(blur(x*x)-u*u+blur(y*y)-v*v+.03**2))
    def edge(a):return np.hypot(sobel(a,0),sobel(a,1)).flatten()
    return dict(psnr=psnr(pred,ref),ssim=sim[5:-5,5:-5].mean(),
                gradient_corr=np.corrcoef(edge(x),edge(y))[0,1],lap=contrast(pred))

def main():
    train=TARGETS[1]
    ref=reference(train)
    search=[dict(k=k,**metrics(render(train,sphere,k),ref)) for k in [10,20,40,80]]
    write(OUT/'search.csv',search)
    k=max(search,key=lambda r:r['psnr'])['k']
    fitted=fit(train,ref,k)
    rows=[]
    for name in TARGETS:
        ref=reference(name)
        images=[ref]
        for label,cov,count,col,back in [
                ('base',sphere,0,rgb,np.zeros(3)), ('mean',sphere,0,rgb,bg),
                ('filter_black',sphere,k,rgb,np.zeros(3)), ('filter',sphere,k,rgb,bg),
                ('pca',ellipsoid,k,rgb,bg), ('trained',ellipsoid,k,fitted,bg)]:
            pred=render(name,cov,count,col,back)
            rows.append(dict(view=name,method=label,k=count,**metrics(pred,ref)))
            if label!='filter_black':
                images.append(pred)
            print(name,label,round(rows[-1]['psnr'],3),round(rows[-1]['ssim'],4))
        save_rgb(str(OUT/name),hstack(images))
    write(OUT/'views.csv',rows)

if __name__=='__main__':
    main()
