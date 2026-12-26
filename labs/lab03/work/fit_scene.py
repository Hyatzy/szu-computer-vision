"""[INPUT] 非检验机位的彩色图、相机和 stereo.py 生成的深度。
[OUTPUT] 每组近邻视角拟合的三维高斯与检验图，优化曲线、对照表和梯度自检。
[POS] 通过 C++ 内核实现真实相机下的多视角优化。评分函数与训练函数分离。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import csv,os,ctypes as ct,subprocess,tempfile,sys,time
from pathlib import Path
import numpy as np
import cv2
from stereo import ROOT,DATA,OUT,cam,near,source,depth,allowed,inv,name,_TEST
from gsplat.imaging import load_rgb,save_rgb,undistort
from run_all import hstack
from extend import metrics,render,sphere
_temp=tempfile.TemporaryDirectory()
libpath=Path(_temp.name)/'trace.so'
subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-fPIC','-shared',
                str(ROOT/'gaussian_fit.cpp'),'-o',str(libpath)],check=True)
call=ct.CDLL(str(libpath)).trace_gaussians
call.restype=ct.c_double
call.argtypes=[ct.c_int]*3+[ct.c_void_p]*2+[ct.c_double]+[ct.c_void_p]*4
def trace(g,i,truth=None,blur=.095,coverage=False):
    assert g.dtype==np.float64 and g.flags.c_contiguous and g.shape[1]==16
    a=cam(i) if isinstance(i,int) else i
    c=np.r_[a.R.flatten(),a.t,a.K[0,0]/2,a.K[1,1]/2,a.K[0,2]/2,a.K[1,2]/2]
    im=np.empty((240,135,3),np.float64)
    if truth is not None:
        truth=np.ascontiguousarray(truth,np.float64)
        assert truth.shape==im.shape
        grad=np.zeros_like(g)
    cov=np.empty(im.shape[:2],np.float64)
    ptr=lambda x:x.ctypes.data
    loss=call(*im.shape[:2],len(g),ptr(c),ptr(g),blur,ptr(im),
              ptr(truth) if truth is not None else None,ptr(grad) if truth is not None else None,ptr(cov) if coverage else None)
    if truth is None:return (im,cov) if coverage else im
    return im,loss,grad

def seed(i,step=2):
    # 在高分辨率源图中选择中心，利用相机标定反投影，轴长以像素足迹计。
    a=cam(i)
    rho,q=depth(i)
    h,w=rho.shape
    sel=np.s_[step//2::step,step//2::step]
    ys,xs=np.mgrid[:h,:w]
    ray=np.stack([xs,ys,np.ones_like(xs)],-1)[sel].reshape(-1,3)
    z=1/rho[sel].ravel().astype(float)
    g=np.zeros((len(z),16),np.float64)
    g[:,:3]=((ray@inv.T)*z[:,None]-a.t)@a.R
    g[:,3:6]=source(i)[sel].reshape(-1,3)
    g[:,6]=.35+.47*np.sqrt(q[sel].ravel())
    metres=z*step/a.K[0,0]
    g[:,7:]=(np.diag([.55,.55,.20])@a.R).reshape(1,9)*metres[:,None]
    return g,metres

def check():
    g=seed(3)[0][[13152,13153,13154]].copy()
    g[:,6]=.6
    target=np.full((240,135,3),.40)
    im,loss,grad=trace(g,4,target)
    err=[]
    for k in range(16):
        delta=np.zeros_like(g); delta[1,k]=1e-6
        d=(trace(g+delta,4,target)[1]-trace(g-delta,4,target)[1])/2e-6
        err.append(abs(d-grad[1,k])/(1+abs(d)))
    print('gradient check',max(err),flush=True)
    assert max(err)<2e-4
    return max(err)

def image(i):
    assert i in allowed
    # 从高分辨率图缩小后按课程原来的像素中心去畸变。
    return cv2.resize(source(i),(135,240),interpolation=cv2.INTER_AREA).astype(float)

def composite(g,i):
    # 合成预乘颜色，补足低覆盖像素。扩大窗口只在细尺度支撑不足时起作用。
    im,a=trace(g,i,coverage=True)
    alpha=a[:,:,None]
    color=im-.5*(1-alpha)
    valid=np.clip((alpha-.65)/.30,0.,1.)
    rgb=color/np.maximum(alpha,1e-10)
    result=rgb*valid; weight=valid.copy()
    for sigma in (1.,2.,4.,8.,16.,32.):
        smooth=lambda v:cv2.GaussianBlur(v,(0,0),sigma,borderType=cv2.BORDER_REPLICATE)
        area=smooth((a**5))[:,:,None]
        normalized=smooth(rgb*alpha**5)/np.maximum(area,1e-10)
        part=(1-weight)*np.minimum(1.,area/.2)
        result+=normalized*part;weight+=part
    # 只对覆盖不足的区域补色，已被多个高斯覆盖的像素保留原值。
    mix=np.clip((.85-alpha)/.35,0,1)
    return im,np.clip(im*(1-mix)+(result+.5*(1-weight))*mix,0.,1.),a

def fit(i,steps,step=2):
    refs=near(i)[:5]
    assert not set(refs)&set(_TEST)
    seeds=[seed(j,step) for j in refs[:2]]
    g=np.vstack([a for a,b in seeds]);units=np.concatenate([b for a,b in seeds])[:,None]
    anchors=g.copy()
    frames={j:image(j) for j in refs}
    init=trace(g,i)
    m=np.zeros_like(g);v=np.zeros_like(g)
    rate=np.ones_like(g)
    rate[:,:3]=units*.055
    rate[:,3:6]=.015
    rate[:,6]=.024
    rate[:,7:]=units*.022
    curve=[]
    for k in range(steps):
        j=refs[[0,1,2,0,1,3,1,0,4,1,0][k%11]]
        _,loss,grad=trace(g,j,frames[j])
        grad[:,:3]+=.001*(g[:,:3]-anchors[:,:3])/units**2
        grad[:,7:]+=.001*(g[:,7:]-anchors[:,7:])/units**2
        grad[:,6]+=.0001
        m*=.9;m+=.1*grad
        v*=.99;v+=.01*grad**2
        lr=(.13+.87*(1-k/steps)**1.1)*np.sqrt(1-.99**(k+1))/(1-.9**(k+1))
        g-=lr*rate*m/(np.sqrt(v)+1e-8)
        g[:,3:6]=np.clip(g[:,3:6],0.,1.)
        g[:,6]=np.clip(g[:,6],.002,.985)
        curve.append(dict(target=i,iteration=k+1,source=j,loss=loss/frames[j].size))
    return init,g,curve

def reference(i):
    f=(DATA if i in [1,60,76] else ROOT/'sources')/name(i)
    return undistort(load_rgb(f),np.diag([.5,.5,1])@cam(i).K,cam(i).dist)

def write(path,rows):
    with (OUT/path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def run(ids,steps):
    np.seterr(over='ignore',invalid='ignore',divide='ignore')
    cv2.setNumThreads(1)
    assert set(ids).issubset(set(_TEST))
    checks=check()
    summary=[];log=[]
    for i in ids:
        t=time.perf_counter()
        init,g,curve=fit(i,steps)
        raw,estimate,area=composite(g,i)
        assert np.isfinite(estimate).all()
        log+=curve
        seconds=time.perf_counter()-t
        # 写完预测才读目标 RGB 评分；旧渲染器用相同重建中的筛点基准。
        save_rgb(OUT/f'pred_{i}.png',estimate)
        np.savez_compressed(OUT/f'fit_{i}.npz',gaussians=g.astype('float32'))
        prev=render(name(i),sphere,20)
        ref=reference(i)
        for key,v in [('nearest',image(near(i)[0])),('sparse',prev),('dense',init),('trained',raw),('composite',estimate)]:
            summary.append(dict(view=i,model=key,**metrics(v,ref),mse=np.mean((ref-v)**2),count=len(g) if key not in ('nearest','sparse') else '',steps=steps if key in ('trained','composite') else 0,trained_coverage=float(np.mean(area>.65)) if key in ('trained','composite') else '',source=' '.join(map(str,near(i)[:5]))))
        print(i,[(q['model'],round(q['psnr'],3),round(q['ssim'],4)) for q in summary[-4:]],'seconds',round(seconds,1),flush=True)
        save_rgb(OUT/f'baseline_{i}.png',prev)
        save_rgb(OUT/f'row_{i}.png',hstack([ref,prev,init,estimate]))
        save_rgb(OUT/f'alpha_{i}.png',hstack([raw,np.repeat(area[:,:,None],3,axis=2),estimate]))
        save_rgb(OUT/f'gt_{i}.png',ref)
        write('scores.csv',summary);write('loss.csv',log)
    write('gradient.csv',[dict(parameters=16,relative_error=checks)])
if __name__=='__main__':
    run([int(k) for k in sys.argv[2:]] or _TEST,int(sys.argv[1]) if len(sys.argv)>1 else 55)
