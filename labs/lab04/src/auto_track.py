"""[INPUT] 顺序传入的候选框、置信度与可选角点位移。没有目标坐标、身份或标签入口。
[OUTPUT] 自动出现、消失、短暂恢复的唯一编号轨迹。可选录像后处理。
[POS] 关联步骤与打分完全分离。录像后处理不用于实时模式。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


def overlap(a,b):
    left=np.maximum(a[:,None,:2],b[None,:,:2])
    right=np.minimum(a[:,None,2:4],b[None,:,2:4])
    wh=np.maximum(0,right-left)
    inter=wh[:,:,0]*wh[:,:,1]
    aa=(a[:,2]-a[:,0])*(a[:,3]-a[:,1])
    bb=(b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    return inter/np.maximum(1e-9,aa[:,None]+bb[None,:]-inter)


def detections(boxes,low,nms):
    b=np.asarray(boxes,dtype=float).reshape(-1,6)
    b=b[(b[:,4]>=low)&(b[:,2]>b[:,0])&(b[:,3]>b[:,1])]
    if not len(b):
        return b
    b=b[np.argsort(-b[:,4],kind='stable')]
    if nms<1 and len(b)>1:
        conflict=np.triu(overlap(b,b)>=nms,1)
        keep=np.ones(len(b),bool)
        for i in np.flatnonzero(conflict.any(1)):
            if keep[i]:
                keep[conflict[i]]=False
        b=b[keep]
    return b


def record(idx,det,source=0):
    return [int(idx),*[round(float(x),2) for x in det[:4]],round(float(det[4]),5),int(det[5]),source]


class Greedy:
    """逐帧按相邻框重叠率从大到小连接。一帧未检出即失去编号。"""
    def __init__(self,score=.25,min_iou=.3):
        self.next_id=1
        self.score=score
        self.min_iou=min_iou
        self.last=np.empty((0,6))
        self.ids=[]

    def step(self,boxes):
        b=detections(boxes,self.score,.75)
        score=overlap(self.last,b)
        i,j=np.where(score>=self.min_iou)
        ids=[0]*len(b)
        taken=set()
        for k in np.argsort(-score[i,j],kind='stable'):
            if i[k] not in taken and ids[j[k]]==0:
                taken.add(i[k])
                ids[j[k]]=self.ids[i[k]]
        for j in range(len(b)):
            if not ids[j]:
                ids[j]=self.next_id
                self.next_id+=1
        self.last=b
        self.ids=ids
        return [record(k,det) for k,det in zip(ids,b)]


@dataclass(frozen=True)
class Params:
    low:float=.075
    start:float=.24
    instant:float=.55
    hits:int=2
    buffer:int=12
    decay:float=.55
    affinity:float=.205
    nms:float=.72
    bridge:int=0
    flow:float=0.


class Tracker:
    """每段视频独立分配编号。状态保存上次观测、速度、可见次数与间隔。"""
    def __init__(self,p=Params()):
        self.p=p
        self.tracks={}
        self.next_id=1
        self.frame=-1

    def associate(self,keys,b,moves=None):
        if not len(b) or not keys:
            return {}
        old=[self.tracks[k] for k in keys]
        last=np.array([t[0][:4] for t in old])
        vel=np.array([t[1] for t in old])
        age=np.array([self.frame-t[2] for t in old])[:,None]
        # 短时外推中心和尺寸，长间隔逐渐降低速度的作用。
        delta=vel*np.minimum(age,5+np.sqrt(age))
        fallback=.77
        if self.p.flow:
            if moves is None:
                raise ValueError("缺少当前帧的光流")
            from auto_motion import local
            move,q=local(moves,last)
            w=np.minimum(1,q*self.p.flow)*(age==1)
            prior=(delta[:,:2]+delta[:,2:])*.5
            delta+=np.tile(w*(move-prior),(1,2))
            fallback=.77-.54*w
        pred=last+delta
        wh=np.maximum(last[:,2:]-last[:,:2],1)
        ref=(pred[:,:2]+pred[:,2:])*.5
        box=np.clip(pred[:,2:]-pred[:,:2],wh*.56,wh*1.84)
        pred=np.column_stack((ref-.5*box,ref+.5*box))
        iou=np.maximum(overlap(pred,b),fallback*overlap(last,b))
        bwh=b[:,2:4]-b[:,:2]
        ctr=(b[:,2:4]+b[:,:2])*.5
        dist=(ref[:,None]-ctr[None])/(.5*(box[:,None]+bwh[None]))
        norm=(dist*dist).sum(axis=2)
        size=np.abs(np.log(bwh[None]/box[:,None])).sum(axis=2)
        close=np.exp(-2.4*norm-1.4*size)
        # 低置信度框可延续已有轨迹。久未更新、大小突变及类别冲突降低优先级。
        cats=np.array([t[0][5] for t in old])[:,None]
        mismatch=(cats!=b[None,:,5])
        cycle=(cats==1)|(cats==3)
        bike=(b[None,:,5]==1)|(b[None,:,5]==3)
        penalty=(.014*mismatch+.20*(cycle!=bike)+.035*np.sqrt(age-1)
                 +.025*np.minimum(size,2)+.025*((age>1)&(b[None,:,4]<self.p.start)))
        cost=.72*iou+.28*close+.08*(b[None,:,4]-.5)-penalty
        cost=np.where(cost>=self.p.affinity,cost,0.)
        i,j=linear_sum_assignment(cost,maximize=True)
        return {int(y):keys[x] for x,y in zip(i,j) if cost[x,y]>0}

    def step(self,boxes,moves=None):
        p=self.p
        self.frame+=1
        b=detections(boxes,p.low,p.nms)
        keys=list(self.tracks)
        used=self.associate(keys,b,moves)
        active=set(used.values())
        out=[]
        for i,d in enumerate(b):
            if i in used:
                k=used[i]
                before,velocity,ts,hits,confirmed=self.tracks[k]
                v=(d[:4]-before[:4])/(self.frame-ts)
                keep=p.decay if hits>=2 else .1
                velocity=keep*velocity+(1-keep)*v
                hits+=1
            elif d[4]>=p.start:
                k=self.next_id
                self.next_id+=1
                hits,confirmed,velocity=1,False,np.zeros(4)
            else:
                continue
            confirmed=confirmed or hits>=p.hits or d[4]>=p.instant
            self.tracks[k]=(d,velocity,self.frame,hits,confirmed)
            if confirmed:
                out.append(record(k,d))
        bridged=[]
        for k in keys:
            if k in active:
                continue
            d,vel,ts,hits,confirmed=self.tracks[k]
            gap=self.frame-ts
            if not confirmed or gap>=p.buffer:
                del self.tracks[k]
            elif hits>=3 and gap<=p.bridge:
                det=d.copy()
                det[:4]+=vel*gap
                if min(det[2:4]-det[:2])>1:
                    bridged.append((k,det))
        if bridged:
            current=np.array([r[1:5]for r in out],dtype=float).reshape(-1,4)
            ok=(overlap(np.array([x[1] for x in bridged]),current)<.45).all(1)
            out.extend(record(k,d,1) for (k,d),add in zip(bridged,ok) if add)
        return sorted(out)


def refine(frames, min_hits=3, peak=.30, gap=5, smooth=.20):
    """只适用于录像。清掉短暂误报，在同一编号的两次观测之间插值。"""
    pieces=defaultdict(list)
    for i,rows in enumerate(frames):
        for r in rows:
            if r[7]==0:
                pieces[r[0]].append((i,r))
    out=[[]for _ in frames]
    for k,items in pieces.items():
        if len(items)<min_hits or max(r[5] for _,r in items)<peak:
            continue
        xy=np.array([r[1:5] for _,r in items])
        for j,(i,r) in enumerate(items):
            val=xy[j]
            if j and j+1<len(items) and items[j+1][0]-items[j-1][0]==2:
                val=(1-2*smooth)*val+smooth*(xy[j-1]+xy[j+1])
            out[i].append(record(k,[*val,r[5],r[6]]))
            if j==0:
                continue
            t,before=items[j-1]
            if 1<i-t<=gap+1:
                for ii in range(t+1,i):
                    a=(ii-t)/(i-t)
                    pred=(1-a)*xy[j-1]+a*xy[j]
                    out[ii].append(record(k,[*pred,min(before[5],r[5]),r[6]],2))
    return out


def run(dets,method='online',params=Params(),post=None,moves=None):
    tracker=Greedy() if method=='greedy' else Tracker(params)
    if moves is None or method=='greedy':
        rows=[tracker.step(boxes) for boxes in dets]
    else:
        assert len(moves)==len(dets)
        rows=[tracker.step(boxes,m) for boxes,m in zip(dets,moves)]
    return refine(rows,**(post or {})) if method=='offline' else rows
