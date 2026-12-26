"""[INPUT] 实验一宽视角组的远景裁片或可选的九张原图，无需卷尺数据。
[OUTPUT] 相机内参、观测点对、独立帧重投影误差与稳定性对照。
[POS] 实验二的旋转自标定。输出坐标以 1280 × 960 全幅为准。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent
VIEW = ROOT / 'camera_views'
OUT = ROOT / 'results/calibration'
CENTER = np.array([639.5, 479.5])
SCALE = 1280 / 2048
BASE_F = 27.0 * 1600 / np.hypot(36, 24)


def write(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(source):
    VIEW.mkdir(exist_ok=True)
    info = []
    for i in range(1, 10):
        path = Path(source) / f'{i:02}.jpg'
        with Image.open(path) as im:
            exif = im.getexif()
            meta = exif.get_ifd(34665)
            assert im.size == (4096, 3072) and exif.get(274, 1) == 1
            assert exif[272] == 'DNN-AN00' and meta[41989] == 27 and abs(float(meta[37386])-6.12)<.001
            info.append(dict(frame=i, name=path.name, width=4096, height=3072,
                             model=exif[272], focal_mm=float(meta[37386]), equivalent_mm=meta[41989],
                             source_sha256=sha256(path.read_bytes()).hexdigest()))
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        crop = cv2.resize(gray, (2048,1536), interpolation=cv2.INTER_AREA)[:600]
        assert cv2.imwrite(str(VIEW/f'{i:02}.png'), crop)
    write(VIEW/'views.csv', info)


def features():
    detector = cv2.SIFT_create(nfeatures=5200, contrastThreshold=.018)
    items = {}
    for i in range(1,10):
        im = cv2.imread(str(VIEW/f'{i:02}.png'), cv2.IMREAD_GRAYSCALE)
        assert im.shape == (600,2048)
        key, desc = detector.detectAndCompute(im, None)
        xy = np.array([v.pt for v in key], np.float64)
        desc = np.sqrt(desc / (desc.sum(axis=1,keepdims=True)+1e-10))
        items[i] = xy, desc
    return items


def pairs():
    result = {}
    items = features()
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def distinct(first, second):
        return {a.queryIdx:a.trainIdx for a,b in matcher.knnMatch(first,second,k=2)
                if a.distance < .75*b.distance}
    for group in ((1,3,5,7,9),(2,4,6,8)):
        for i in group:
            for j in group:
                if not (0 < j-i <= 4):
                    continue
                left,a = items[i]
                right,b = items[j]
                fwd = distinct(a,b)
                rev = distinct(b,a)
                matched = [(u,v) for u,v in fwd.items() if rev.get(v)==u]
                if len(matched)<35:
                    continue
                u,v = np.array(matched).T
                x,y = left[u], right[v]
                _,mask = cv2.findHomography(x,y,cv2.USAC_MAGSAC,4.,maxIters=6000,confidence=.999)
                if mask is None or mask.sum() < 30:
                    continue
                points = np.column_stack((x,y))[mask.ravel()>0]
                # 每个局部网格取一个匹配，避免窗框等重复结构占据绝大多数观测。
                _,k = np.unique((points[:,:2]//14).astype(int), axis=0, return_index=True)
                points = points[k]
                if len(points) < 30:
                    continue
                points = (points+.5)*SCALE-.5
                result[i,j] = points[np.random.default_rng(i*100+j).permutation(len(points))]
                print('pair',i,j,'mutual',len(u),'used',len(points),flush=True)
    return result


def save_pairs(groups):
    rows = []
    for (a,b),values in groups.items():
        for n,(x,y,u,v) in enumerate(values):
            rows.append(dict(i=a,j=b,id=n,x=x,y=y,u=u,v=v))
    write(OUT/'pairs.csv',rows)


def load_pairs():
    groups={}
    with (OUT/'pairs.csv').open() as f:
        for r in csv.DictReader(f):
            pair = int(r['i']), int(r['j'])
            groups.setdefault(pair,[]).append([float(r[k]) for k in ('x','y','u','v')])
    return {k:np.array(v) for k,v in groups.items()}


def unpack(theta):
    f, k1, k2, dx, dy = np.pad(theta, (0, 5-len(theta)))
    return f, k1, k2, CENTER + [dx,dy]


def rays(xy,theta):
    f,a,b,c = unpack(theta)
    u = (xy-c)/f
    q = u
    for _ in range(6):
        r = np.sum(q*q,axis=1,keepdims=True)
        q = u/(1+r*(a+b*r))
    v = np.column_stack((q,np.ones(len(q))))
    return v/np.linalg.norm(v,axis=1,keepdims=True)


def project(r,theta):
    f,a,b,c = unpack(theta)
    x = r[:,:2]/r[:,2:]
    s = np.sum(x*x,axis=1,keepdims=True)
    return c+f*x*(1+s*(a+b*s))


def rotation(a,b,f):
    weights = np.ones(len(a))
    for _ in range(4):
        u,_,vh = np.linalg.svd((a.T*weights)@b)
        rot = u@np.diag([1.,1.,np.linalg.det(u@vh)])@vh
        weights = 1/np.sqrt(1+np.sum(((a@rot-b)*f)**2,axis=1))
    return rot


def residual(xy, theta, held=False):
    a,b = rays(xy[:,:2],theta),rays(xy[:,2:],theta)
    # 仅用偶数行匹配为留出的新图对确定旋转，奇数行测误差。
    fit = slice(None,None,2) if held else slice(None)
    test = slice(1,None,2) if held else slice(None)
    r = rotation(a[fit],b[fit],theta[0])
    return project(a[test]@r,theta)-xy[test,2:]


# 参数向量依次为 f、k1、k2、主点横向偏移、主点纵向偏移。
PARAMETERS={'exif':[], 'focus':[0], 'radial':[0,1], 'center':[0,3,4],
            'radial_center':[0,1,3,4], 'principal':[0,1,2,3,4]}


def fit(groups,name):
    active=PARAMETERS[name]
    def expand(s):
        t=np.zeros(5)
        t[active]=s
        return t
    def fun(t):
        return np.concatenate([residual(v,expand(t)).ravel() for v in groups.values()])
    init = [BASE_F,0.,0.,0.,0.]
    low = [740,-.15,-.18,-40,-40]
    high = [1250,.15,.18,40,40]
    ans = least_squares(fun,np.array(init)[active],bounds=(np.array(low)[active],np.array(high)[active]),loss='soft_l1',
                        f_scale=.55, x_scale='jac',ftol=1e-9)
    assert ans.success
    return expand(ans.x)


def test(groups,theta,held):
    e = np.concatenate([np.linalg.norm(residual(x,theta,held),axis=1) for x in groups.values()])
    return dict(n=len(e),median_px=np.median(e),p90_px=np.quantile(e,.9),
                mean_px=e.mean(),rmse_px=np.sqrt(np.mean(e**2)))


def calibrate(groups):
    train = {k:v for k,v in groups.items() if k[0]%2}
    val = {k:v for k,v in groups.items() if not k[0]%2}
    assert len(train)>=4 and len(val)>=3
    rows=[]
    for name in PARAMETERS:
        theta=fit(train,name) if PARAMETERS[name] else np.array([BASE_F])
        f,k1,k2,c=unpack(theta)
        for use,subset in [('train',train),('test',val)]:
            record=dict(model=name,split=use,f_px=f,k1=k1,k2=k2,cx=c[0],cy=c[1],
                        **test(subset,theta,use=='test'))
            rows.append(record)
            print(name,use,'theta',theta.round(5),'p50 / p90',round(record['median_px'],4),
                  round(record['p90_px'],4),'n',record['n'],flush=True)
    write(OUT/'intrinsics.csv',rows)
    # 在所有留出帧上存逐点误差，以便不重新拟合也能检查累积分布。
    curves=[]
    for pair,points in val.items():
        results={}
        for row in rows:
            if row['split']!='train':
                continue
            theta=np.array([row['f_px'],row['k1'],row['k2'],row['cx']-CENTER[0],row['cy']-CENTER[1]])
            results[row['model']]=np.linalg.norm(residual(points,theta,True),axis=1)
        for j in range(1,len(points),2):
            curves.append(dict(i=pair[0],j=pair[1],id=j,**{k:v[j//2] for k,v in results.items()}))
    write(OUT/'holdout.csv',curves)
    hold=[]
    for i in [1,3,5,7,9]:
        remain={k:v for k,v in train.items() if i not in k}
        for name in ('center','radial_center','principal'):
            t=fit(remain,name)
            f,a,b,c=unpack(t)
            hold.append(dict(removed=i,model=name,f_px=f,k1=a,k2=b,cx=c[0],cy=c[1],**test(val,t,True)))
    write(OUT/'camera_folds.csv',hold)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='从同镜头远景估计等效内参')
    parser.add_argument('--source', type=Path, help='指定实验一的宽视角目录，重新生成远景裁片')
    parser.add_argument('--reuse',action='store_true',help='使用已有匹配重算内参')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(3)
    cv2.setRNGSeed(27)
    if args.source:
        assert not args.reuse
        prepare(args.source)
    if not args.reuse:
        save_pairs(pairs())
    calibrate(load_pairs())
