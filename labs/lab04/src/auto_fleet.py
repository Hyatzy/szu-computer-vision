"""[INPUT] KITTI Tracking 原始矩形标注及同一批 21 段自动框，保持预测原样。
[OUTPUT] 按轿车、厢式车、货车清点轨迹发现、逐帧命中及同号覆盖。
[POS] 补充检验车型范围。矩形与 MOTS 可见区不同，禁止混合分母。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from collections import Counter,defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import numpy as np
from auto_detect import PARTS,load
from auto_score import assign
from auto_track import overlap
from traffic_data import ROOT,save_csv

VEHICLES=('Car','Van','Truck')
METHODS=('nano','flow','sensitive','memory','sensitive_memory')


def references(file,key,frames):
    raw=file.read(f'training/label_02/{int(key[1:]):04d}.txt')
    entries=[[]for _ in range(frames)]
    lookup={}
    for line in raw.decode().splitlines():
        r=line.split()
        k=int(r[1])
        label=r[2]
        if label not in VEHICLES:
            continue
        t=int(r[0])
        coords=tuple(map(float,r[6:10]))
        assert k>=0 and 0<=t<frames and coords[2]>coords[0] and coords[3]>coords[1]
        assert lookup.setdefault(k,label)==label
        entries[t].append((k,coords))
    return entries,lookup,hashlib.sha256(raw).hexdigest()


def measure(video,labels,tracks):
    assert len(video)==len(tracks)
    total=Counter()
    hits=defaultdict(list)
    for gt,pred in zip(video,tracks):
        total.update(x[0]for x in gt)
        g=np.array([x[1]for x in gt]).reshape(-1,4)
        d=np.array([x[1:5]for x in pred]).reshape(-1,4)
        iou=overlap(g,d)
        for i,j in assign(iou,iou>=.50):
            hits[gt[i][0]].append(pred[j][0])
    assert set(total)==set(labels)
    for k,n in sorted(total.items()):
        win=hits[k]
        yield dict(ident=k,label=labels[k],frames=n,matched=len(win),found=int(bool(win)),
                   same=max(Counter(win).values(),default=0),changes=sum(i!=j for i,j in zip(win,win[1:])))


def compute(data,records):
    results=[]
    details=[]
    with ZipFile(data/'data_tracking_label_2.zip')as file:
        for split in ('dev','held','extra'):
            for key in PARTS[split]:
                if not key.startswith('K'):
                    continue
                for method in METHODS:
                    path=records/'tracks'/method/(key+'.json.gz')
                    raw=load(path)
                    assert raw['seq']==key and raw['method']==method
                    t=raw['tracks']
                    frames,labels,source=references(file,key,len(t))
                    rows=list(measure(frames,labels,t))
                    tag=dict(split=split,seq=key,method=method)
                    details.extend(dict(tag,**r)for r in rows)
                    results.append(dict(tag,images=raw['images_sha256'],reference=source,
                                        frames=len(t),outputs=sum(map(len,t)),gt=sum(map(len,frames)),
                                        tp=sum(r['matched']for r in rows),objects=len(labels),
                                        found=sum(r['found']for r in rows)))
    return details,results


def summary(details):
    groups=defaultdict(list)
    for r in details:
        for s in ([r['split'],'held+extra']if r['split']!='dev' else ['dev']):
            groups[s,r['method'],r['label']].append(r)
    for (s,m,label),rows in groups.items():
        def total(k):
            return sum(r[k] for r in rows)
        yield dict(split=s,method=m,label=label,objects=len(rows),found=total('found'),
                   frames=total('frames'),tp=total('matched'),recall=total('matched')/total('frames'),
                   same80=sum(5*r['same']>=4*r['frames'] for r in rows),ids=total('changes'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description='KITTI Tracking 的独立车型复核。所有车辆框共同匹配，不要求识别车型。')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--records',type=Path,default=ROOT/'outputs/auto/records')
    p.add_argument('--output',type=Path,default=ROOT/'runs/fleet')
    a=p.parse_args()
    cars,videos=compute(a.data,a.records)
    rows=list(summary(cars))
    save_csv(a.output/'fleet.csv',rows)
    save_csv(a.output/'fleet_vehicles.csv',cars)
    save_csv(a.output/'fleet_videos.csv',videos)
    for item in rows:
        if item['split']=='held+extra' and item['method'] in ('flow','sensitive'):
            print(item)
