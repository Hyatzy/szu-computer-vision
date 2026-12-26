"""[INPUT] Poster 相机位姿、内参和 270×480 的邻近 RGB 图。
[OUTPUT] 只用非检验图估计各源视角的逆深度和置信度。
[POS] 高斯初始化。目标相机只提供位姿，不读取目标颜色或二维匹配。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from gsplat.colmap_io import load_scene
from gsplat.imaging import undistort, load_rgb

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'poster_data'
OUT=ROOT.parent/'outputs'/'novel'
OUT.mkdir(parents=True,exist_ok=True)
_TEST=(1,60,76,6,12,65,72)
def name(i):return f'frame_{i:05d}.png'
_,_,_,cams,K,dist,_=load_scene(DATA,270)
K=K.copy()
K[:2,2]-=.5
inv=np.linalg.inv(K)
def cam(i):return cams[name(i)]
allowed=sorted({int(p.stem[6:]) for p in (ROOT/'sources4').glob('*.png')}-set(_TEST))
def transfer(i,j):
    a,b=cam(i),cam(j)
    rot=b.R@a.R.T
    return K@rot@inv,K@(b.t-rot@a.t)
def near(i):
    def score(j):
        a,b=cam(i),cam(j)
        R=b.R@a.R.T
        return np.linalg.norm(b.t-R@a.t)+3*np.linalg.norm(R-np.eye(3))
    return sorted((j for j in allowed if i!=j),key=score)
@lru_cache(None)
def source(i):
    assert i in allowed
    return undistort(load_rgb(ROOT/'sources4'/name(i)),cam(i).K,dist)
def norm(i):
    im=source(i)
    # 亮度和色彩都参与匹配，截断明显遮挡引起的大误差。
    return np.clip(im*255+.5,0,255).astype(np.uint8)
def blur(x,k):return cv2.blur(x,(k,k))
def sweep(i):
    partners=near(i)[:4]
    im=norm(i)
    h,w=im.shape[:2]
    inputs=[(*transfer(i,j),norm(j)) for j in partners]
    inv_d=np.linspace(.045,.68,96,dtype=np.float32)
    def cost(u):
        errors=[]
        for mat,t,other in inputs:
            warp=mat.copy()
            warp[:,2]+=u*t
            z=cv2.warpPerspective(other,warp,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=(255,0,255))
            err=cv2.transform(cv2.absdiff(im,z),np.float32([[.3,.5,.2]]))
            err=np.minimum(err,50).astype(np.float32)
            errors.append(.50*blur(err,3)+.32*blur(err,7)+.18*blur(err,15))
        a,b,c,d=errors
        # 最近两张优先，另外两张给纹理重复处提供第二个基线。
        return (.25*(a+b)+.22*np.minimum(a,b)+.20*np.minimum(c,d)+.04*(c+d))
    c=np.stack([cost(u) for u in inv_d])
    idx=c.argmin(0)
    y,x=np.indices((h,w))
    low=c[idx,y,x]
    left=c[(idx-1).clip(0),y,x];right=c[(idx+1).clip(max=len(c)-1),y,x]
    du=.5*(left-right)/np.maximum(left+right-2*low,1e-4)
    rho=inv_d[idx]+du.clip(-.5,.5)*(inv_d[1]-inv_d[0])
    # 仅用源图的邻域聚合，抑制平坦处的孤立深度跳变。
    strength=np.exp(-low/10)*np.clip((c.mean(0)-low)/6,.025,1.)
    major=cv2.medianBlur(rho,5)
    rho=np.where(abs(major-rho)>.05,major,rho)
    for k in (5,9):
        guide=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype(np.float32)
        num=rho*strength
        den=strength.copy()
        for dy,dx in [(0,k//2),(0,-k//2),(k//2,0),(-k//2,0)]:
            shift=lambda f:np.roll(f,(dy,dx),(0,1))
            weight=shift(strength)*np.exp(-abs(guide-shift(guide))/10)
            if dy>0:weight[:dy]=0
            if dy<0:weight[dy:]=0
            if dx>0:weight[:,:dx]=0
            if dx<0:weight[:,dx:]=0
            num+=shift(rho)*weight;den+=weight
        rho=num/np.maximum(den,1e-8)
    return rho.clip(.045,.68),strength
@lru_cache(None)
def depth(i):
    assert i in allowed
    f=OUT/f'depth_{i:05d}.npz'
    if not f.exists():
        rho,weight=sweep(i)
        np.savez_compressed(f,rho=rho,weight=weight)
    a=np.load(f)
    return a['rho'],a['weight']

if __name__=='__main__':
    cv2.setNumThreads(1)
    for i in _TEST:
        print(i,near(i)[:5],flush=True)
    for i in dict.fromkeys(j for i in _TEST for j in near(i)[:3]):
        d,w=depth(i);print('depth',i,np.percentile(1/d,[5,50,95]),flush=True)
