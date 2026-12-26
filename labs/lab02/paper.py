"""[INPUT] 手机原图、纸面粗角点、远景内参、经确认的完整 A4 尺寸与单独的评分读数。
[OUTPUT] 纸边拟合与四角，几何模型逐点预测和鲁棒性检验。
[POS] 只拟合图像边界。跨场景标尺与神经网络的预测分别评估。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import csv
import cv2
import numpy as np
from selfcal import ROOT, OUT, CENTER, BASE_F, write, rays, unpack

def table(name):
    with (ROOT/name).open(encoding='utf-8-sig') as fp:
        return list(csv.DictReader(fp))

def markers():
    manual = table('markers.csv')
    assert [s['point'] for s in manual]==TAGS
    return np.array([list(map(float,list(s.values())[1:])) for s in manual]).reshape(6,4,2)

def records():
    labels=table('measurements.csv')
    ids=[r['scene']+r['id'] for r in labels]
    assert ids==TAGS
    return ids,labels,markers()


def camera():
    data=table('results/calibration/intrinsics.csv')
    r=next(s for s in data if s['model']=='principal' and s['split']=='train')
    t=np.array([float(r[k]) for k in ['f_px','k1','k2','cx','cy']])
    t[-2:]-=CENTER
    return t

def line_edges(image, start, end, radius=18, count=110):
    # 只在标记边缘的中间段搜索。将强度和颜色梯度相加，再对各法线做抛物线亚像素插值。
    tangent=(end-start)/np.linalg.norm(end-start)
    inward=np.array([-tangent[1],tangent[0]])
    anchors=start+(end-start)*np.linspace(.085,.915,count)[:,None]
    across=np.arange(-radius,radius+1)
    uv=anchors[:,None,:]+inward*across[None,:,None]
    values=cv2.remap(image,uv.astype('float32'),None,cv2.INTER_LINEAR).astype(float)
    smooth=cv2.GaussianBlur(values,(7,5),1.25)
    score=np.linalg.norm(smooth[:,2:]-smooth[:,:-2],axis=2)
    score*=np.exp(-.5*(across[1:-1]/(radius*(.45 if radius==9 else .68)))**2)
    arg=1+score[:,1:-1].argmax(axis=1)
    mid=np.arange(count)
    a,b,c=[score[mid,arg+pos] for pos in [-1,0,1]]
    delta=np.clip(.5*(a-c)/np.minimum(a-2*b+c,-1e-8),-.5,.5)
    dist=across[arg+1]+delta
    return anchors+inward*dist[:,None], b

def robust_line(pts,strength):
    # 用加权正交距离拟合直线。逐步减小偏离边线的测点权重。
    trust=np.clip(strength/max(np.median(strength),.1),.05,1.25)
    weights=trust.copy()
    for step in range(9):
        center=np.average(pts,axis=0,weights=weights)
        d=pts-center
        normal=np.linalg.eigh((d.T*weights)@d)[1][:,0]
        residual=d@normal
        tol=max(.18,.75*(.78**step))
        weights=trust/(1+(residual/tol)**2)
    return np.r_[normal, -center@normal],residual

def refine(im, corners, radius=18):
    scale=im.shape[1]/1280
    assert im.shape==(3072,4096,3)
    uv=(corners+.5)*scale-.5
    samples = []
    for start,end in zip(uv,np.roll(uv,-1,axis=0)):
        x,b=line_edges(im,start,end,radius)
        samples.append(((x+.5)/scale-.5,b))
    return samples

def undistort(p,theta):
    if theta is None:return p
    d=rays(p,theta)
    return d[:,:2]/d[:,2,None]*theta[0]+CENTER+theta[3:5]

def intersections(samples,theta=None):
    lines=[];res=[]
    for xy,b in samples:
        line,err=robust_line(undistort(xy,theta),b)
        lines.append(line)
        res.append(np.median(abs(err)))
    cross=np.cross(np.roll(lines,1,axis=0),np.array(lines))
    return cross[:,:2]/cross[:,2,None],np.array(res)

def locate(radius=18, q=None):
    q=markers() if q is None else q
    files=sorted((ROOT/'photos').glob('*.jpg'))
    assert len(files)==3
    groups=[]
    for i in (0,3):
        im=cv2.imread(str(files[i//3]))
        for k in range(i,i+3):groups.append(refine(im,q[k],radius))
    return groups

def dimensions(quads):
    dist=np.linalg.norm(np.roll(quads,-1,axis=-2)-quads,axis=-1)
    width=(dist[...,0]+dist[...,2])*.5
    height=(dist[...,1]+dist[...,3])*.5
    area=.5*abs(np.sum(quads[...,0]*np.roll(quads[...,1],-1,axis=-1)
                           -quads[...,1]*np.roll(quads[...,0],-1,axis=-1),axis=-1))
    return width,height,np.sqrt(area)

# 使用者确认两组均为 210 × 297 mm 的完整 A4 纸。原点取纸面中心。
OBJECT=np.array([[-.105,-.1485,0.],[.105,-.1485,0.],[.105,.1485,0.],[-.105,.1485,0.]])
NOMINAL=np.array([BASE_F,0.,0.,0.,0.])
TAGS=['A1','A2','A3','B1','B2','B3']


def pose(theta,quad):
    # 输入已在无畸变坐标内。采用相机前方 Z 分量，不用到光心的欧氏距离。
    f,_,_,c=unpack(theta)
    k=np.array([[f,0.,c[0]],[0.,f,c[1]],[0.,0.,1.]])
    ok,r,t=cv2.solvePnP(OBJECT,np.ascontiguousarray(quad),k,None,flags=cv2.SOLVEPNP_ITERATIVE)
    assert ok
    rot=cv2.Rodrigues(r)[0]
    xyz=OBJECT@rot.T+t.ravel()
    assert xyz[:,2].min()>0
    uv=cv2.projectPoints(OBJECT,r,t,k,None)[0].reshape(-1,2)
    angle=np.degrees(np.arccos(np.clip(rot[2,2],-1,1)))
    return float(t[2,0]),float(np.linalg.norm(quad-uv,axis=1).mean()),angle,xyz


def choose(samples,theta):
    # 四角的平均重投影偏差超过一个标注像素才把搜索半径从 18 缩到 9 个原图像素。
    # 两次都不看卷尺距离。若重投影没有改善，保留原范围。
    wide=intersections(samples[18],theta)[0]
    cost=pose(theta,wide)[1]
    narrow=intersections(samples[9],theta)[0]
    return 9 if cost>1. and pose(theta,narrow)[1]<cost else 18


def fit_geometry(candidates,theta,variant):
    quads=[];detail=[];xyz=[]
    for idx,samples in enumerate(candidates):
        radius=choose(samples,theta) if variant=='gate' else int(variant)
        quad,errors=intersections(samples[radius],theta)
        raw=intersections(samples[radius])[0]
        z,res,tilt,coords=pose(theta,quad)
        width,height,root_area=dimensions(quad)
        detail.append(dict(point=TAGS[idx],radius=radius,edge_px=errors.mean(),reproj_px=res,
                           tilt_deg=tilt,width_px=width,height_px=height,uncorrected_px=dimensions(raw)[1],
                           height_z=theta[0]*.297/height,area_z=theta[0]*np.sqrt(.21*.297)/root_area,
                           pnp_z=z))
        quads.append(quad)
        xyz.append(coords)
    return np.stack(quads),detail,np.stack(xyz)


def vals(records,key):
    return np.array([r[key] for r in records]).reshape(2,3)


def one_anchor(length,z):
    # 输出 [场景,参照点,待测点]，只用参照点的距离。评分时严格剔除对角线。
    return (length*z)[:,:,None]/length[:,None,:]


def other_scene(length,z):
    return np.median(length*z,axis=1)[::-1,None]/length


def compare(name,scheme,pred,truth,mask,rows,points):
    p,z=pred[mask],np.broadcast_to(truth,pred.shape)[mask]
    e=np.abs(p-z)
    rows.append(dict(method=name,protocol=scheme,n=len(e),mae_m=e.mean(),max_m=e.max(),
                     rmse_m=np.sqrt((e**2).mean()),absrel=(e/z).mean()))
    for indices,pr,ref in zip(np.argwhere(mask),p,z):
        scene='AB'[indices[0]]
        target=scene+str(indices[-1]+1)
        if len(indices)==3:
            source=scene+str(indices[1]+1)
            assert source!=target
        else:
            source='BA'[indices[0]] if scheme=='other_scene' else 'no_range'
        points.append(dict(method=name,protocol=scheme,reference=source,target=target,
                           true_m=ref,pred_m=pr,signed_m=pr-ref,abs_m=abs(pr-ref)))


def score_geometry(variants,z):
    rows=[];points=[]
    use=np.ones((2,3),dtype=bool)
    other=np.broadcast_to(~np.eye(3,dtype=bool),(2,3,3))
    first=other.copy()
    first[:,1:,:]=False
    for name,item in variants.items():
        for key in ['pnp_z','height_z','area_z']:
            compare(name+'_'+key,'no_range',vals(item,key),z,use,rows,points)
        for key,lens in [('height',vals(item,'height_px')),('pose',1/vals(item,'pnp_z'))]:
            compare(name+'_'+key,'other_scene',other_scene(lens,z),z,use,rows,points)
            p=one_anchor(lens,z)
            compare(name+'_'+key,'first_anchor',p,z[:,None,:],first,rows,points)
            compare(name+'_'+key,'rotate_anchor',p,z[:,None,:],other,rows,points)
    for name,lens in [('old',dimensions(markers())[1].reshape(2,3)),
                      ('same_edges',vals(variants['gate'],'uncorrected_px'))]:
        compare(name,'other_scene',other_scene(lens,z),z,use,rows,points)
        p=one_anchor(lens,z)
        compare(name,'first_anchor',p,z[:,None,:],first,rows,points)
        compare(name,'rotate_anchor',p,z[:,None,:],other,rows,points)
    write(OUT/'geometry_scores.csv',rows)
    write(OUT/'geometry_points.csv',points)


def sensitivity(samples,anchor,z):
    tests=[]
    for row in table(OUT/'camera_folds.csv'):
        if row['model']!='principal':
            continue
        t=np.array([float(row[k]) for k in ['f_px','k1','k2','cx','cy']])
        t[-2:]-=CENTER
        _,records,_=fit_geometry(samples,t,'gate')
        near=one_anchor(vals(records,'height_px'),z)[:,0,1:]
        tests.append(dict(drop=row['removed'],pnp_mae=np.mean(abs(vals(records,'pnp_z')-z)),
                          near_mae=np.mean(abs(near-z[:,1:]))))
    write(OUT/'geometry_folds.csv',tests)
    # 给定的 ±1 cm 是灵敏度场景，不对卷尺精度作假设。
    checks=[]
    for da in (-.01,0,.01):
        for db in (-.01,0,.01):
            reference=z.copy()
            reference[:,0]+=[da,db]
            pred=one_anchor(anchor,reference)[:,0,1:]
            checks.append(dict(shift_A1=da,shift_B1=db,mae_m=abs(pred-z[:,1:]).mean()))
    write(OUT/'anchor_offsets.csv',checks)


def planar_check(gate):
    # 反例。用已校正的平面轮廓重估焦距，固定主点、像素纵横比和畸变。
    # 两组纸面都近似正对相机，焦距与平移的耦合很强。结果不回写主标定。
    f,_,_,c=unpack(camera())
    initial=np.array([[f,0.,c[0]],[0.,f,c[1]],[0.,0.,1.]])
    flags=sum(getattr(cv2,'CALIB_'+k) for k in ['USE_INTRINSIC_GUESS','FIX_PRINCIPAL_POINT',
              'FIX_ASPECT_RATIO','ZERO_TANGENT_DIST','FIX_K1','FIX_K2','FIX_K3'])
    checks=[]
    for name,points in [('A',gate[:3]),('B',gate[3:]),('AB',gate)]:
        result=cv2.calibrateCameraExtended([OBJECT.astype('float32')]*len(points),
                list(points.astype('float32')),(1280,960),initial.copy(),None,flags=flags)
        checks.append(dict(views=name,focal_px=result[1][0,0],
                           std_px=result[5].ravel()[1],rms_px=result[0]))
    write(OUT/'planar_check.csv',checks)


def estimate():
    # 从照片、粗轮廓、相机参数独立生成 A4 尺寸法预测。
    pairs=[{18:a,9:b} for a,b in zip(locate(18),locate(9))]
    methods={};details=[];corners=[];surfaces=[]
    for name,t,mode in [('exif',NOMINAL,'18'),('wide',camera(),'18'),
                        ('narrow',camera(),'9'),('gate',camera(),'gate')]:
        quad,detail,xyz=fit_geometry(pairs,t,mode)
        if name=='gate':
            planar_check(quad)
        methods[name]=detail
        details.extend(dict(method=name,**r) for r in detail)
        for i,(q,world) in enumerate(zip(quad,xyz)):
            for vertex,(uv,coord) in enumerate(zip(q,world)):
                corners.append(dict(method=name,point=TAGS[i],vertex=vertex,x=uv[0],y=uv[1]))
                if name=='gate':
                    surfaces.append(dict(point=TAGS[i],vertex=vertex,x=coord[0],y=coord[1],z=coord[2]))
    write(OUT/'paper_estimates.csv',details)
    write(OUT/'paper_corners.csv',corners)
    write(OUT/'paper_planes.csv',surfaces)
    return pairs,methods


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    samples,methods=estimate()
    # 上述尺寸法预测已经落盘，此处才读取卷尺读数。
    _,labels,_=records()
    z=np.array([float(r['meters']) for r in labels]).reshape(2,3)
    score_geometry(methods,z)
    sensitivity(samples,vals(methods['gate'],'height_px'),z)
    for row in table(OUT/'geometry_scores.csv'):
        if row['method'] in ['exif_pnp_z','gate_pnp_z','gate_height','same_edges','old','narrow_pose','wide_height']:
            print(row['method'],row['protocol'],row['n'],round(float(row['mae_m'])*100,3),'cm')

if __name__=='__main__':
    main()
