"""[INPUT] 原图直缩 768 的逐点预测、手机照片、Depth8 光学图和毫米深度。
[OUTPUT] results/validate 的双向校准、密集验证、透视点云和可视化。
[POS] 与课程主实验独立，校准只用另一场景的三点，公开验证图不参与选参。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import csv, math
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import ultralytics
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/validate'
OUT.mkdir(exist_ok=True)
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def fit(a,b,inverse=False):
    if inverse:
        a,b=1/a,1/b
    return np.linalg.lstsq(np.column_stack([a,np.ones_like(a)]),b,rcond=None)[0]

def pairs():
    with (ROOT/'results/optimize/points.csv').open() as f:
        table=sorted(csv.DictReader(f),key=lambda r:r['point'])
    z,p=[np.array([float(r[key]) for r in table]).reshape(2,3) for key in ('truth_m','direct768')]
    rows=[]
    for i in [0,1]:
        j=1-i
        r=z[i]/p[i]
        a,b=fit(p[i],z[i]);c,d=fit(p[i],z[i],True)
        inv=c/p[j]+d
        assert np.all(inv>0)
        models={'raw':p[j],'near':p[j]*r[0],'middle':p[j]*r[1],'far':p[j]*r[2],
                'median':p[j]*np.median(r),'affine':a*p[j]+b,'inverse':1/inv}
        for key,v in models.items():
            err=abs(v-z[j])
            rows.append(dict(train='AB'[i],test='AB'[j],method=key,mae=err.mean(),
                             absrel=(err/z[j]).mean(),max_error=err.max(),
                             near=v[0],middle=v[1],far=v[2],span=v[2]-v[0]))
    write('calibration',rows)
    return np.median(z/p)

def cloud():
    # EXIF 焦距折算为方形像素近似内参。未经棋盘格标定，不用于测量。
    with (ROOT/'measurements.csv').open() as f:
        photo=Image.open(ROOT/'photos'/next(csv.DictReader(f))['image'])
    f35=photo.getexif().get_ifd(34665)[41989]
    z=np.load(ROOT/'results/prescale/A_768_direct.npy')
    h,w=z.shape
    rgb=np.asarray(ImageOps.exif_transpose(photo).convert('RGB').resize((w,h)))
    f=float(f35)*math.hypot(w,h)/math.hypot(36,24)
    y,x=np.mgrid[0:h:4,0:w:4]
    z=z[y,x]
    keep=(z>0)&np.isfinite(z)
    xyz=np.stack([(x-(w-1)/2)*z/f,(y-(h-1)/2)*z/f,z],axis=-1)[keep]
    data=np.empty(len(xyz),dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
    data['xyz'],data['rgb']=xyz,rgb[y,x][keep]
    head=['ply','format binary_little_endian 1.0',f'comment approximate fx=fy={f:.3f}',
          f'element vertex {len(data)}']+['property float '+k for k in 'xyz']+[
          'property uchar '+k for k in ('red','green','blue')]+['end_header','']
    with (OUT/'sceneA.ply').open('wb') as fp:
        fp.write('\n'.join(head).encode())
        data.tofile(fp)
    fig,ax=plt.subplots(figsize=(5.5,3.4),layout='constrained')
    ax.scatter(xyz[:,0],xyz[:,2],s=.32,c=data['rgb']/255,lw=0)
    ax.set(xlabel='X (m)',ylabel='Z (m)',title='A  /  top view, approximate intrinsics')
    ax.set_aspect('equal',adjustable='datalim')
    fig.savefig(OUT/'cloud.png',dpi=170)
    plt.close(fig)
    print('focal px, vertices',f,len(xyz))

def evaluate(scale):
    assert ultralytics.__version__=='8.4.220'
    model=YOLO(ROOT/'yolo26n-depth.pt')
    dataset=ROOT/'depth8-png'
    imgs=sorted((dataset/'images/val').glob('*.jpg'))
    assert len(imgs)==4
    rows=[]
    fig,axes=plt.subplots(4,4,figsize=(11,8.6),layout='constrained')
    for num,im in enumerate(imgs):
        raw=cv2.imread(str(im))
        depth=cv2.imread(str(dataset/'depth/val'/(im.stem+'.png')),cv2.IMREAD_UNCHANGED)
        assert depth.dtype==np.uint16 and depth.shape==raw.shape[:2]
        z=depth.astype(np.float64)/1000
        pred=[model.predict(str(im),device='cpu',imgsz=s,verbose=False)[0].depth.data.cpu().numpy() for s in (384,768)]
        assert all(v.shape==z.shape for v in pred)
        common=(z>0)&np.all([np.isfinite(v)&(v>0) for v in pred],axis=0)
        for method,v in [('384',pred[0]),('768',pred[1]),('phone_scale_768',scale*pred[1])]:
            err=np.abs(z[common]-v[common])
            rows.append(dict(image=im.stem,method=method,n=err.size,nonzero=int((z>0).sum()),
                         total=z.size,mae=err.mean(),absrel=(err/z[common]).mean(),
                         rmse=np.sqrt(np.mean(err**2)),bias=np.mean(v[common]-z[common]),scale=scale if 'phone' in method else 1))
        np.savez_compressed(OUT/(im.stem+'.npz'),p384=pred[0],p768=pred[1],valid=common)
        axes[num,0].imshow(raw[:,:,::-1])
        for ax,v in zip(axes[num,1:],(z,*pred)):
            m=ax.imshow(np.where(common,v,np.nan),cmap='magma',vmin=0,vmax=8)
        for ax in axes[num]:
            ax.set_xticks([]);ax.set_yticks([])
        axes[num,0].set_ylabel('V'+str(num+1))
    for ax,title in zip(axes[0],('RGB','Depth8 (m)','384','768')):
        ax.set_title(title)
    fig.colorbar(m,ax=axes[:,1:],shrink=.72,label='Depth (m)')
    fig.savefig(OUT/'depth8.png',dpi=168)
    write('dense',rows)
    print('phone scale',scale)
    for method in ('384','768','phone_scale_768'):
        q=[r for r in rows if r['method']==method]
        print(method,[(r['n'],round(r['mae'],4)) for r in q],
            'macro',np.mean([r['mae'] for r in q]),np.mean([r['absrel'] for r in q]),
            'micro',sum(r['mae']*r['n'] for r in q)/sum(r['n'] for r in q))
if __name__=='__main__':
    cloud()
    evaluate(pairs())
