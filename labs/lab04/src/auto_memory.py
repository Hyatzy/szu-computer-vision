"""[INPUT] 同一视频自上一时刻到当前的观测框与内部编号。
[OUTPUT] 对原地停留后短时消失的车辆，尝试沿用先前显示的编号。
[POS] 附加的在线身份恢复。只允许重命名，不能增删观测、改坐标或读标注。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from collections import deque
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from auto_detect import PARTS,dump,load
from auto_track import overlap

VARIANTS={'memory':'flow','sensitive_memory':'sensitive'}


def stable(history):
    """取过去较完整的车身作为参照。若在画面中持续移动则不沿用编号。"""
    if len(history)<5:
        return None
    a=np.asarray(history,float)
    size=a[:,2:]-a[:,:2]
    top=np.argsort(-np.prod(size,axis=1),kind='stable')[:max(5,(len(a)*2+2)//3)]
    choose=a[top]
    ref=np.median(choose,axis=0)
    wh=np.maximum(12.,ref[2:]-ref[:2])
    diff=(choose-ref)/np.tile(wh,2)
    if np.median(np.max(np.abs(diff),axis=1))>.105:
        return None
    centers=.5*(a[:,:2]+a[:,2:])
    k=max(2,len(a)//3)
    drift=np.abs(np.median(centers[:k],axis=0)-np.median(centers[-k:],axis=0))/wh
    if max(drift)>.24:
        return None
    return ref


class Parked:
    def __init__(self):
        self.t=-1
        self.next_id=1
        self.active={}
        self.recent={}

    def step(self,rows):
        self.t+=1
        t=self.t
        self.recent={k:v for k,v in self.recent.items() if t-v[0]<=30}
        self.active={k:m for k,m in self.active.items() if m in self.recent}
        # 沿用上一时刻的内部关联。只将未被使用的旧编号交给新出现的轨迹。
        current={r[0] for r in rows}
        assert len(current)==len(rows)
        mapping={k:self.active[k] for k in current if k in self.active}
        occupied=set(mapping.values())
        new=[r for r in rows if r[0] not in mapping]
        if new:
            pool=[]
            for ident,(last,cycle,buf) in self.recent.items():
                if ident in occupied:
                    continue
                rect=stable(buf)
                if rect is not None:
                    pool.append((ident,rect,cycle,last))
            if pool:
                a=np.array([v[1] for v in pool])
                b=np.array([r[1:5] for r in new])
                iou=overlap(a,b)
                same=np.array([v[2] for v in pool])[:,None]==np.array([r[6] in (1,3) for r in new])
                # 分隔同一车道上前后两辆车。区间越长，要求越接近原位置。
                age=t-np.array([v[3] for v in pool])[:,None]
                ab=a[:,2:]-a[:,:2]
                bb=b[:,2:]-b[:,:2]
                dist=(a[:,:2]+a[:,2:])[:,None]-(b[:,:2]+b[:,2:])[None]
                error=np.abs(dist)/np.maximum(ab[:,None]+bb[None],10)
                ok=same & (iou>=.45+.004*age) & (error.max(axis=2)<.34)
                score=np.where(ok,iou-.003*age,0.)
                rr,cc=linear_sum_assignment(score,maximize=True)
                for i,j in zip(rr,cc):
                    if ok[i,j]:
                        mapping[new[j][0]]=pool[i][0]
        out=[]
        for r in rows:
            raw=r[0]
            if raw not in mapping:
                mapping[raw]=self.next_id
                self.next_id+=1
            idx=mapping[raw]
            if idx in self.recent:
                history=self.recent[idx][2]
            else:
                history=deque(maxlen=30)
            history.append(r[1:5])
            self.recent[idx]=(t,r[6] in (1,3),history)
            out.append([idx,*r[1:]])
        assert len(set(mapping.values()))==len(out)
        chosen=set(mapping.values())
        self.active={k:m for k,m in self.active.items() if m not in chosen}
        self.active.update(mapping)
        return out


def process(record,variant):
    assert record['method']==VARIANTS[variant]
    tracker=Parked()
    result=[tracker.step(rows) for rows in record['tracks']]
    assert all([r[1:] for r in a]==[r[1:] for r in b] for a,b in zip(record['tracks'],result))
    return dict(record,method=variant,prior=record['method'],tracks=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='从逐帧记录恢复短时遮挡前的稳定编号')
    p.add_argument('--tracks',type=Path,required=True)
    p.add_argument('--split',choices=PARTS,default='all')
    args=p.parse_args()
    for key in PARTS[args.split]:
        for variant,original in VARIANTS.items():
            current=load(args.tracks/original/(key+'.json.gz'))
            dest=args.tracks/variant
            dest.mkdir(exist_ok=True,parents=True)
            dump(process(current,variant),dest/(key+'.json.gz'))
        print(key,flush=True)
