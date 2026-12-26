"""[INPUT] 两张手机原图、纸面姿态、测点和本机 YOLO26n-depth。
[OUTPUT] 原图及八个单位平移下的逐点预测和重采样对照。
[POS] 只在未平移的源图拟合仿射关系。位移和测试深度不参与定标。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from itertools import product
import cv2
import numpy as np
from paper import ROOT,OUT,table,records,vals,write
from phone_transfer import create_model,forward,scale_maps,transfer

INTERPOLATION={'linear':cv2.INTER_LINEAR, 'area':cv2.INTER_AREA,
               'cubic':cv2.INTER_CUBIC,'lanczos':cv2.INTER_LANCZOS4}
SHIFTS=list(product((0,-1,1),repeat=2))


def predict_xy(model,im,positions,how,dx,dy):
    small=cv2.resize(im,(640,640),interpolation=how)
    depth=forward(model,small,640,640)
    r,c=np.mgrid[-2:3,-2:3]
    patch=[]
    for x,y in positions:
        uv=np.stack([x+c+dx*1279/4095,y+r+dy*959/3071],axis=-1)
        grid=cv2.remap(depth,uv.astype(np.float32),None,cv2.INTER_LINEAR)
        assert grid.min()>0
        patch.append(float(np.median(grid)))
    return patch


def generate():
    model=create_model()
    _,labels,_=records()
    result=[]
    for i,scene in enumerate('AB'):
        part=labels[3*i:3*i+3]
        xy=np.array([[int(r['x']),int(r['y'])] for r in part])
        im=cv2.imread(str(ROOT/'photos'/part[0]['image']))
        for dx,dy in SHIFTS:
            shifted=cv2.warpAffine(im,np.array([[1.,0,dx],[0,1.,dy]]),(4096,3072),
                        flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)
            for name,how in INTERPOLATION.items():
                p=predict_xy(model,shifted,xy,how,dx,dy)
                result.append(dict(scene=scene,dx=dx,dy=dy,kernel=name,p1=p[0],p2=p[1],p3=p[2]))
    write(OUT/'shift_raw.csv',result)


def evaluate():
    data=table(OUT/'shift_raw.csv')
    a4=vals([r for r in table(OUT/'paper_estimates.csv') if r['method']=='gate'],'pnp_z').astype(float)
    z=np.array([float(r['meters']) for r in records()[1]]).reshape(2,3)
    out=[]
    for name in INTERPOLATION:
        raw=np.array([[float(r[k]) for k in ('p1','p2','p3')] for r in data if
                      r['kernel']==name]).reshape(2,len(SHIFTS),3)
        assert SHIFTS[0]==(0,0)
        for ref,key in [(a4,'A4'),(z,'tape')]:
            coeff=scale_maps(raw[:,0,:],ref,'affine')
            for j,(dx,dy) in enumerate(SHIFTS):
                p=transfer(raw[:,j,:],coeff)
                e=abs(p-z)
                out.append(dict(kernel=name,reference=key,dx=dx,dy=dy,mae_m=e.mean(),max_m=e.max(),
                                **dict(zip(['A1','A2','A3','B1','B2','B3'],p.ravel()))))
            if key=='A4':
                values=[r['mae_m'] for r in out[-len(SHIFTS):]]
                print(name,'原始、九组平均、最差（厘米）',
                      np.round(100*np.array([values[0],np.mean(values),max(values)]),3))
    write(OUT/'shift_scores.csv',out)


if __name__=='__main__':
    generate()
    evaluate()
