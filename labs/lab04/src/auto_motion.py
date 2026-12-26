"""[INPUT] 未标注的相邻图像。光流落点必须通过反向校验。
[OUTPUT] 逐帧局部位移，供快速横移和车载相机转弯时关联编号。
[POS] 只用当前帧与前一帧。磁盘缓存和视频入口共用相同的图像函数。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import hashlib
from pathlib import Path
import cv2
import numpy as np
from auto_detect import images, PARTS
from traffic_data import open_data, decode


def gray(image):
    small=cv2.resize(image,None,fx=.625,fy=.625,interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)


def points(old,new):
    if old is None:
        return np.empty((0,4),np.int16)
    a=cv2.goodFeaturesToTrack(old,maxCorners=620,qualityLevel=.005,minDistance=5,blockSize=4)
    if a is None:
        return np.empty((0,4),np.int16)
    cfg=dict(winSize=(15,15),maxLevel=3,criteria=(3,20,.02))
    b,status,err=cv2.calcOpticalFlowPyrLK(old,new,a,None,**cfg)
    prev,back,_=cv2.calcOpticalFlowPyrLK(new,old,b,a.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**cfg)
    accept=(status[:,0]>0)&(back[:,0]>0)&(err[:,0]<34)&(np.linalg.norm((prev-a)[:,0],axis=1)<1.1)
    moves=np.column_stack((a[accept,0],b[accept,0]-a[accept,0]))
    return np.rint(moves*8/.625).astype(np.int16)


def local(points8,rects):
    if len(points8)==0:
        return np.zeros((len(rects),2)),np.zeros((len(rects),1))
    p=points8.astype(float)/8.
    center=(rects[:,:2]+rects[:,2:])*.5
    size=np.maximum(22,rects[:,2:]-rects[:,:2])
    rx=(p[None,:,0]-center[:,None,0])/size[:,None,0]
    ry=(p[None,:,1]-center[:,None,1])/size[:,None,1]
    cost=rx*rx+ry*ry
    near=np.argpartition(cost,min(8,len(p)-1),axis=1)[:,:9]
    radius=np.take_along_axis(cost,near,axis=1)
    shifts=p[near,2:]
    med=np.median(shifts,axis=1)
    spread=np.median(np.linalg.norm(shifts-med[:,None],axis=-1),axis=1)
    coverage=np.median(radius,axis=1)
    q=(1/(1+coverage*.68+spread*.20))[:,None]
    return med,q


def build(base,key,out):
    raw=[]
    prev=None
    sums=hashlib.sha256()
    with open_data(base,key) as z:
        for name in images(z,key):
            b=z.read(name)
            sums.update(hashlib.sha256(b).digest())
            nxt=gray(decode(b,1))
            raw.append(points(prev,nxt))
            prev=nxt
    offsets=np.cumsum([0]+list(map(len,raw)))
    dest=out/(key+'.npz')
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,images=sums.hexdigest(),moves=np.vstack(raw),idx=offsets)
    dest.with_suffix('.tmp').replace(dest)
    print(key,len(raw),offsets[-1],flush=True)


def read_moves(file,digest):
    with np.load(file,allow_pickle=False) as data:
        assert data['images'].item()==digest
        pos=data['idx']
        a=data['moves']
        return [a[i:j]for i,j in zip(pos,pos[1:])]


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='从原始画面提取位移')
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--split',choices=PARTS,default='dev')
    ap.add_argument('--keys',nargs='+',choices=PARTS['all'])
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    for key in args.keys or PARTS[args.split]:
        if not args.resume or not (args.output/(key+'.npz')).exists():
            build(args.data,key,args.output)
