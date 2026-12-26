"""[INPUT] 失败例三张原图，柱面投影与地面单应模块。
[OUTPUT] 输出/field 的共同像素残差、跑道边界、缝合与地面保护带对照。
[POS] 固定中间图坐标，分开检验位置、重投影区域与多频带融合。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from pathlib import Path
import csv
import cv2
import numpy as np
from run_compare import (load_image,stitch_wide,residual_flow,correct_ground,
                         seam_labels,seam_blend,fast_crop,save)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'输出/field'
OUT.mkdir(parents=True,exist_ok=True)

def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def residual(layers,j,g):
    mag,m,(x,y),_=residual_flow(layers[1],layers[j],(g[1],g[j]))
    a=np.full(layers[1][1].shape,np.nan,np.float32)
    a[y:y+len(m),x:x+m.shape[1]][m]=mag[m]
    return a

def edges(layer):
    # 沿固定画布列，用 R-G 从红色跑道下降到灰色带的首个稳定跳变定位。
    im,valid=layer
    col=im[:,:,0].astype(np.float32)-im[:,:,1]
    q=cv2.GaussianBlur(col,(7,5),1.2)
    coords={}
    for x in range(200,1801,20):
        for y in range(866,960):
            if valid[y-5:y+6,x].all() and q[y-1,x]>=35>q[y,x] and q[y-5,x]>45 and q[y+5,x]<25:
                coords[x]=y
                break
    return coords

def multi(layers,gains,lab):
    h,w=lab.shape
    blender=cv2.detail_MultiBandBlender()
    blender.setNumBands(4)
    blender.prepare((0,0,w,h))
    for i,((im,valid),gain) in enumerate(zip(layers,gains)):
        m=((lab==i)&(valid>0)).astype('uint8')*255
        blender.feed((im*gain).astype('int16'),m,(0,0))
    return np.clip(blender.blend(None,None)[0],0,255).astype('uint8')

def main():
    paths=sorted((ROOT/'原图/失败例').glob('*.jpg'))
    ims=[cv2.resize(load_image(p),(2048,1536),interpolation=cv2.INTER_AREA) for p in paths]
    r=stitch_wide(ims,paths)
    g=r.info['exposure_gains']
    fix,_=correct_ground(ims,r,g)
    guard,_=correct_ground(ims,r,g,start=.03,ramp=.03)
    y=(np.arange(fix[1][1].shape[0])[:,None]+r.offset[1])/r.scale
    rows=[];lines=[]
    target=edges(r.layers[1])
    for j in [0,2]:
        errors=[residual(l,j,g) for l in [r.layers,fix,guard]]
        common=np.isfinite(errors[0])&np.isfinite(errors[1])
        for region,mask in [('far',y<-.05),('ground',y>.03),('transition',(y>0)&(y<.03)),
                            ('deep',y>.06)]:
            m=(common if region in ('far','ground') else common&np.isfinite(errors[2]))&mask
            for name,a in zip(('raw','standard','guard'),errors):
                if name=='guard' and region in ('far','ground'):
                    continue
                rows.append(dict(neighbor=j+1,region=region,variant=name,n=m.sum(),
                             median=np.median(a[m]),p95=np.percentile(a[m],95),above5=np.mean(a[m]>5)))
        # 量测柱面上同列的色带下缘，与 DIS 光流相互独立的测量方法。
        a,b,c=[edges(l[j]) for l in [r.layers,fix,guard]]
        for x in sorted(target.keys()&a.keys()&b.keys()&c.keys()):
            lines.append(dict(neighbor=j+1,x=x,anchor_y=target[x],before=a[x],after=b[x],guard=c[x]))
    write('common',rows);write('boundary',lines)
    valid=r.valid&np.any([m>0 for _,m in fix],axis=0)&np.any([m>0 for _,m in guard],axis=0)
    crop=fast_crop(valid)
    labels,_=seam_labels(fix,g)
    seam=(labels[:,1:]!=labels[:,:-1])&(labels[:,1:]>=0)&(labels[:,:-1]>=0)
    in_crop=np.zeros_like(labels,bool)
    in_crop[crop.y:crop.y+crop.height,crop.x:crop.x+crop.width]=1
    seam &= in_crop[:,:-1]&in_crop[:,1:]
    measures=[]
    for tag,gains in [('off',[1.]*3),('on',g)]:
        for algorithm,func in [('narrow',seam_blend),('multi',multi)]:
            img=func(fix,gains,labels)
            gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype(np.float32)
            jump=np.abs(np.diff(gray,axis=1))[seam]
            measures.append(dict(exposure=tag,blend=algorithm,mean=jump.mean(),p95=np.percentile(jump,95),
                        lap=np.abs(cv2.Laplacian(gray,cv2.CV_32F))[in_crop].mean()))
            save(OUT/f'{tag}_{algorithm}.jpg',crop.apply(img),quality=95)
    write('fusion',measures)
    # 只改变过渡位置，比较同一来源图上的护栏形变。
    out=seam_blend(guard,g,seam_labels(guard,g)[0])
    save(OUT/'guard.jpg',crop.apply(out),quality=95)
    for j in (0,2):
        xy=np.s_[743:905,470:1450]
        save(OUT/f'rail{j+1}.png',np.vstack([l[j][0][xy] for l in (r.layers,fix,guard)]))
    print(len(lines),'common color edges')
if __name__=='__main__':
    main()
