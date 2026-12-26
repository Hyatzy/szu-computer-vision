"""[INPUT] 体育场横移组三张原图、旧投影和地面单应。
[OUTPUT] 输出/structure 下的护栏结构、共同点位移、跑道边缘与新全景。
[POS] 用围栏深度单独建模，跑道用稀疏双向角点估计平滑残差，再独立评价。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import numpy as np
import cv2,csv
from field_test import ROOT,load_image,stitch_wide,correct_ground,fast_crop,seam_labels,seam_blend,edges,residual,save
from parallax_fix import _canvas_to_image
OUT=ROOT/'输出/structure'
OUT.mkdir(parents=True,exist_ok=True)
def write(key,rows):
    with (OUT/(key+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def displacement(a,b,y0):
    # 地面上的特征点估计局部配准残差，不用 DIS 也不用评估色带的坐标。
    im1,im2=[cv2.cvtColor(x[0],cv2.COLOR_RGB2GRAY) for x in (a,b)]
    valid=cv2.erode(a[1]&b[1],np.ones((19,19),np.uint8));valid[:y0]=0
    u=cv2.goodFeaturesToTrack(im1,9000,.0018,6.,mask=valid,blockSize=5)
    args=dict(winSize=(27,27),maxLevel=1,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.005))
    v,f,e=cv2.calcOpticalFlowPyrLK(im1,im2,u,None,**args)
    back,g,_=cv2.calcOpticalFlowPyrLK(im2,im1,v,None,**args)
    d=(v-u)[:,0]
    take=(f[:,0]>0)&(g[:,0]>0)&(e[:,0]<22)&(np.linalg.norm((back-u)[:,0],axis=1)<.45)&(np.linalg.norm(d,axis=1)<8)
    x,y=u[take,0].T;d=d[take]
    h,w=im1.shape
    # 格点上计算局部中位数，再按可信度平滑。外推只在有近邻的区域进行。
    size=42
    ny,nx=h//size+1,w//size+1
    key=(y//size).astype(int)*nx+(x//size).astype(int)
    field=np.zeros((ny,nx,3),np.float32)
    for k in np.unique(key):
        pts=d[key==k]
        weight=min(1.,len(pts)/6.)
        field[k//nx,k%nx]=np.r_[np.median(pts,0),1.]*weight
    field=cv2.GaussianBlur(field,(7,7),.95)
    field=field[:,:,:2]/np.maximum(.05,field[:,:,2:])
    return cv2.resize(field,(nx*size,ny*size),interpolation=cv2.INTER_CUBIC)[:h,:w],len(x)

def structured(ims,r,j,H,delta):
    h,w=r.layers[1][1].shape
    yy,xx=np.indices((h,w),dtype=np.float32)
    horizon=-r.offset[1]
    # 由体育场转入地面时采用与栏杆脚点相同的位移，避免将竖杆下端拉弯。
    depth_row=np.float32(horizon+.030*r.scale)
    down=np.clip((yy-depth_row)/18,0,1)
    x=xx+delta[:,:,0]*down
    y=yy+delta[:,:,1]*down
    # 在中图中取草坪到红跑道的分界。先按列检测，拟合一条二次曲线消除立柱脚干扰。
    anchor=r.layers[1][0].astype(np.float32)
    start=int(horizon+8)
    row=(anchor[:,:,0]-anchor[:,:,1])[start:start+58]>42
    foot=start+row.argmax(0)
    valid=row.any(0)
    xs=np.arange(w)
    for _ in range(3):
        hfit=np.polyval(np.polyfit(xs[valid],foot[valid],2),xs)
        valid=row.any(0)&(abs(hfit-foot)<4.)
    base=np.maximum(y,hfit.astype('float32')[None,:])
    def page(k,y):
        return np.stack(_canvas_to_image(x,y,r,r.rotations[k]),-1)+r.centers[k]
    raw=page(j,y);origin=page(j,base)
    gx=cv2.perspectiveTransform(page(1,base),H)
    # 两个平面在看台下缘相接。过渡带止于栏杆顶部之前。
    # 分层上缘由中图的三个可见坐标近似，未用色带检验列做拟合。
    top=np.polyval(np.polyfit([160,1000,1920],[795,775,765],2),xs)
    weight=np.clip((yy-top[None,:]+5)/3,0,1)
    points=raw+(gx-origin)*weight[:,:,None]
    u,v=points.transpose(2,0,1)
    mask=(u>=0)&(v>=0)&(u<=ims[j].shape[1]-1)&(v<=ims[j].shape[0]-1)
    vals=cv2.remap(ims[j],points.astype('float32'),None,cv2.INTER_LINEAR)
    return vals,mask.astype('uint8')*255

def vertical(im):
    # 统计固定框内接近竖直的长线段与垂线的夹角。位置对全部方法一致。
    z=cv2.cvtColor(im[785:837,180:1850],cv2.COLOR_RGB2GRAY)
    ls=cv2.createLineSegmentDetector().detect(z)[0].reshape(-1,4)
    x,y=(ls[:,2:]-ls[:,:2]).T
    angle=np.degrees(np.arctan2(abs(x),abs(y)))
    good=(abs(y)>=15)&(angle<70)
    return angle[good]

def structured_labels(ls,g,crop):
    # 用原始重叠区域的最短路径选缝，但在看台和护栏处偏好中图，避免切过人物。
    from seam_blend import _gray,_dp_seam,BIG
    yy,xx=np.indices(ls[1][1].shape)
    valid=ls[1][1]>0
    d=cv2.distanceTransform(valid.astype('uint8'),cv2.DIST_L2,3)
    out=np.ones(yy.shape,'int16')
    for j in (0,2):
        shared=valid&(ls[j][1]>0)
        a=_gray(ls[1][0],g[1]);b=_gray(ls[j][0],g[j])
        ga,gb=[cv2.Sobel(q,cv2.CV_32F,1,0) for q in (a,b)]
        cost=abs(a-b)+.25*abs(ga-gb)+.20*(abs(ga)+abs(gb))
        # 避免让接缝从中图的无效边缘或有移动行人的看台中部穿过。
        cost+=np.clip((d-130)*.7,0,85)*((yy>695)&(yy<880))
        cost+=np.clip(10-d,0,10)*25
        cost=np.where(shared,cost,BIG).astype('float32')
        first,last=crop.y,crop.y+crop.height
        # 从有效矩形开始求缝，避免画布外的尖顶强迫两条接缝在中央起步。
        assert shared[first:last].any(1).all()
        path=_dp_seam(cost[first:last])
        print('seam',j,path[800-first],flush=True)
        take=(xx[first:last]<path[:,None] if j==0 else xx[first:last]>path[:,None])
        mask=ls[j][1]>0
        own=~valid&mask
        own[first:last]|=take&mask[first:last]
        out[own]=j
    out[~np.any([v>0 for im,v in ls],axis=0)]=-1
    return out

def main():
    paths=sorted((ROOT/'原图/失败例').glob('*.jpg'))
    ims=[cv2.resize(load_image(p),(2048,1536),interpolation=cv2.INTER_AREA) for p in paths]
    r=stitch_wide(ims,paths)
    g=r.info['exposure_gains']
    old,info=correct_ground(ims,r,g)
    new=list(old);planar=list(old)
    y0=round(-r.offset[1]+r.scale*.03)
    weights=[]
    for j in (0,2):
        delta,n=displacement(old[1],old[j],y0+4)
        H=np.asarray(info[j]['H'])
        planar[j]=structured(ims,r,j,H,delta*0.)
        new[j]=structured(ims,r,j,H,delta)
        weights.append(dict(view=j+1,tracks=n))
    write('tracks',weights)
    crop=fast_crop(r.valid&np.any([m>0 for _,m in old],axis=0)&np.any([m>0 for _,m in new],axis=0))
    bands=[];stats=[];angles=[];jumps=[]
    for label,ls in [('standard',old),('upright',planar),('local',new),('protected',new)]:
        labs=structured_labels(ls,g,crop) if label=="protected" else seam_labels(ls,g)[0]
        im=seam_blend(ls,g,labs)
        ang=vertical(im)
        angles.append(dict(version=label,lines=len(ang),median=np.median(ang),p90=np.percentile(ang,90),above10=np.mean(ang>10)))
        save(OUT/(label+'.jpg'),crop.apply(im),quality=97)
        cuts=crop.apply(labs)
        cross=(cuts[:,1:]!=cuts[:,:-1])&(cuts[:,1:]>=0)&(cuts[:,:-1]>=0)
        gray=cv2.cvtColor(crop.apply(im),cv2.COLOR_RGB2GRAY).astype(float)
        jump=abs(np.diff(gray,axis=1))[cross]
        jumps.append(dict(version=label,mean=np.mean(jump),p95=np.percentile(jump,95)))
        bands.append(im[740:872,260:1090])
    save(OUT/'rail.png',np.vstack([bands[0],bands[-1]]))
    write('rail',angles);write('seams',jumps)
    y=(np.arange(old[1][1].shape[0])[:,None]+r.offset[1])/r.scale
    for j in (0,2):
        errs=[residual(ls,j,g) for ls in (old,planar,new)]
        pts=[edges(ls[j]) for ls in (old,planar,new)]
        target=edges(old[1])
        cols=sorted(set(target).intersection(*[set(p) for p in pts]))
        valid=np.isfinite(np.stack(errs)).all(0)
        for group,subset in [('ground',y>.03),('transition',(y>0)&(y<.03))]:
            mask=valid&subset
            for ver,arr,p in zip(('standard','upright','local'),errs,pts):
                vals=arr[mask]
                stats.append(dict(neighbor=j+1,group=group,variant=ver,n=len(vals),
                     median=np.median(vals),p95=np.percentile(vals,95),above5=np.mean(vals>5),
                     columns=len(cols),edge_mae=np.mean([abs(p[x]-target[x]) for x in cols])))
    write('residual',stats)
    print(angles,weights,crop,flush=True)
if __name__=='__main__':main()
