"""[INPUT] 手机原图、测点坐标、A4 姿态与固定的 YOLO26n-depth 权重。
[OUTPUT] 跨场景系数、单点误差、纸面与距离标定的对照、自标定点云。
[POS] 在每次 A/B 互换中只向拟合函数传递源场景数据。测量值与预测数组分离。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import cv2
import numpy as np
import torch
from selfcal import ROOT,OUT,CENTER,write,rays,project
from paper import records,table,camera,vals,undistort
from multiscene import create_model, metrics
SIZES=(512,640,768,896,1024,1152,1280)


def resample(img, theta, h,w):
    # 在 1280 × 960 的相机坐标中把理想射线映回原照片，输出与直接缩放同尺寸。
    if theta is None:
        return cv2.resize(img,(w,h),interpolation=cv2.INTER_LINEAR)
    y,x=np.mgrid[:h,:w]
    xy=np.column_stack(((x.ravel()+.5)/w*1280-.5,(y.ravel()+.5)/h*960-.5))
    f,_,_,dx,dy=theta
    vec=np.column_stack(((xy-(CENTER+[dx,dy]))/f,np.ones(h*w)))
    uv=(project(vec,theta)+.5)*img.shape[1]/1280-.5
    return cv2.remap(img,uv.reshape(h,w,2).astype('float32'),None,cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REFLECT_101)


def probes(grid,positions,t):
    p=[]
    for u,v in positions:
        if t is None:
            sample=grid[v-2:v+3,u-2:u+3]
        else:
            y,x=np.mgrid[v-2:v+3,u-2:u+3]
            xy=undistort(np.column_stack((x.ravel(),y.ravel())),t)
            sample=cv2.remap(grid,xy.astype('float32').reshape(5,5,2),None,cv2.INTER_LINEAR)
        assert sample.shape==(5,5) and np.isfinite(sample).all() and sample.min()>0
        p.append(float(np.median(sample)))
    return np.array(p)


def forward(model,bgr,h,w):
    pred=model.predict(bgr,imgsz=(h,w),device='cpu',verbose=False)[0].depth.data
    assert tuple(pred.shape)==(h,w)
    return torch.nn.functional.interpolate(pred[None,None],size=(960,1280),
                             mode='bilinear',align_corners=True)[0,0].numpy()


def inputs(model,image,positions,scene):
    readings={}
    grid640=None
    for lens,theta in [('original',None),('corrected',camera())]:
        for w in SIZES:
            for h in (w,w*3//4):
                if theta is not None and w>1024:
                    continue
                im=resample(image,theta,h,w)
                a=forward(model,im,h,w)
                b=forward(model,im[:,::-1].copy(),h,w)[:,::-1]
                if theta is None and h==w==768:
                    np.testing.assert_allclose(a,np.load(ROOT/f'results/prescale/{scene}_768_direct.npy'),
                                               rtol=2e-4,atol=1e-4)
                if theta is None and h==w==640:
                    grid640=a
                for flip,arr in [(0,a),(1,(a+b)/2)]:
                    readings[lens,h,w,flip]=probes(arr,positions,theta)
    return readings,grid640


def fit(p,ref,kind):
    if kind=='median':
        return np.median(ref/p),0.
    if kind=='affine':
        return np.linalg.lstsq(np.column_stack((p,np.ones(len(p)))),ref,rcond=None)[0]
    raise ValueError(kind)


def scale_maps(raw,reference,kind):
    ab=np.stack([fit(raw[s],reference[s],kind) for s in range(2)])
    return ab[::-1].copy()


def transfer(raw,cal):
    return raw*cal[:,0,None]+cal[:,1,None]


def save_cloud(scene,grid,image,theta,a,b):
    # PLY 与 5×5 评分分离。负深度无物理意义，只在导出点云时跳过。
    y,x=np.mgrid[:960:4,:1280:4]
    xy=np.column_stack((x.ravel(),y.ravel()))
    z=grid[y,x].ravel()*a+b
    dirs=rays(xy,theta)
    xyz=dirs/dirs[:,2,None]*z[:,None]
    rgb=cv2.resize(image,(1280,960),interpolation=cv2.INTER_AREA)[y,x,::-1].reshape(-1,3)
    valid=(z>0)&np.isfinite(z)
    out=np.empty(int(valid.sum()),dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
    out['xyz']=xyz[valid]
    out['rgb']=rgb[valid]
    path=OUT/f'phone_{scene}.ply'
    header=['ply','format binary_little_endian 1.0','comment RGB camera XYZ metres; estimated via other-scene A4 transfer',
            f'element vertex {len(out)}']+['property float '+k for k in 'xyz']+[
            'property uchar '+k for k in ('red','green','blue')]+['end_header','']
    with path.open('wb') as fh:
        fh.write('\n'.join(header).encode('ascii'))
        out.tofile(fh)
    with path.open('rb') as fh:
        for line in header[:-1]:
            assert fh.readline().decode().strip()==line
        actual=np.fromfile(fh,dtype=out.dtype)
    assert np.array_equal(out,actual)
    np.testing.assert_allclose(actual['xyz'][:,2],z[valid],atol=2e-6)
    return dict(scene=scene,valid=len(out),excluded=int((~valid).sum()),
                p05=np.quantile(z[valid],.05),median=np.median(z[valid]),p95=np.quantile(z[valid],.95))


def benchmark(data,ref,a4):
    rows=[];details=[]
    for (lens,h,w,flip),x in data.items():
        for label,r,kind in [('raw',None,'none'),('tape',ref,'median'),('tape',ref,'affine'),
                             ('A4',a4,'median'),('A4',a4,'affine')]:
            ab=scale_maps(x,r,kind) if r is not None else np.array([[1.,0.],[1.,0.]])
            pred=transfer(x,ab)
            metadata=dict(lens=lens,h=h,w=w,flip=flip,reference=label,fit=kind)
            # 保留物理上不成立的候选及其有符号预测，不将负值截成更好的分数。
            good=bool(pred.min()>0 and ab[:,0].min()>0)
            err=abs(pred-ref)
            stats=metrics(ref,pred) if good else dict(mae=err.mean(),absrel=(err/ref).mean(),
                rmse=np.sqrt(np.mean(err**2)),delta1='',bias=np.mean(pred-ref),
                within20=np.mean(err<=.2),over=np.mean(pred>ref))
            rows.append(dict(**metadata,valid=int(good),A=err[0].mean(),B=err[1].mean(),**stats))
            for i,target in enumerate('AB'):
                a,b=ab[i]
                for j in range(3):
                    details.append(dict(**metadata,source='BA'[i] if label!='raw' else 'none',
                                target=target+str(j+1),slope=a,offset=b,raw=x[i,j],prediction=pred[i,j],
                                truth=ref[i,j],error=pred[i,j]-ref[i,j]))
    write(OUT/'phone_scores.csv',rows)
    write(OUT/'phone_points.csv',details)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    model=create_model()
    _,labels,_=records()
    a4=vals([r for r in table(OUT/'paper_estimates.csv') if r['method']=='gate'],'pnp_z').astype(float)
    raw=[];grids=[];images=[]
    for i,scene in enumerate('AB'):
        part=labels[3*i:3*i+3]
        im=cv2.imread(str(ROOT/'photos'/part[0]['image']))
        xy=[(int(r['x']),int(r['y'])) for r in part]
        reads,grid=inputs(model,im,xy,scene)
        raw.append(reads)
        grids.append(grid)
        images.append(im)
    data={key:np.stack([s[key] for s in raw]) for key in raw[0]}
    coeff=scale_maps(data['original',640,640,0],a4,'affine')
    cloud=[save_cloud(scene,grids[i],images[i],camera(),*coeff[i]) for i,scene in enumerate('AB')]
    write(OUT/'cloud.csv',cloud)
    truth=np.array([float(r['meters']) for r in labels]).reshape(2,3)
    benchmark(data,truth,a4)
    for row in table(OUT/'phone_scores.csv'):
        if row['h']==row['w'] and row['h'] in ['640','768'] and row['flip']=='0' and row['lens']=='original':
            print(row['w'],row['reference'],row['fit'],round(float(row['mae'])*100,3),'cm')

if __name__=='__main__':
    main()
