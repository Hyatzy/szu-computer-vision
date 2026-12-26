"""[INPUT] 外部视频压缩包及原始车身实例标签。
[OUTPUT] 以独立的逐时刻筛选复核每条可评分车辆轨迹、提示帧和参考越线时刻。
[POS] 不调用跟踪、分割或原任务生成器。核验下游分母是否漏车。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from traffic_data import ALL,DEV,open_data,files
from traffic_metrics import BASE,read,save


def observations(folder,key):
    road = key.startswith('U')
    with open_data(folder,key) as z:
        source,names = files(z,key)
        if road:
            raw = z.read(source+'/annotations.csv').decode('utf-8-sig')
            for r in csv.DictReader(io.StringIO(raw)):
                t = int(r['filename'].split('.')[0][5:])
                if t>200 or r['class']!='vehicle' or int(r['target_id'])<0:
                    continue
                box = tuple(float(r[x]) for x in ('xmin','ymin','xmax','ymax'))
                yield int(r['target_id']),t,box,int(r['width']),int(r['height'])
        else:
            with ZipFile(folder/'instances.zip') as masks:
                for t in range(len(names)):
                    x = masks.read('instances/'+source+f'/{t:06d}.png')
                    labels = cv2.imdecode(np.frombuffer(x,np.uint8),cv2.IMREAD_UNCHANGED)
                    y,x = np.nonzero((labels>=1000)&(labels<2000))
                    ids = labels[y,x]
                    for vehicle in np.unique(ids):
                        sel = ids==vehicle
                        xi,yi = x[sel],y[sel]
                        box = tuple(int(a) for a in (xi.min(),yi.min(),xi.max()+1,yi.max()+1))
                        yield int(vehicle),t,box,labels.shape[1],labels.shape[0]


def audit(folder,key):
    ids = defaultdict(dict)
    potential = defaultdict(list)
    for tag,t,b,w,h in observations(folder,key):
        assert t not in ids[tag]
        ids[tag][t] = b
        x,y,u,v = b
        if x>=2 and y>=2 and u<=w-2 and v<=h-2 and u-x>=24 and v-y>=24:
            potential[tag].append(t)
    actual = []
    for vehicle,valid in potential.items():
        start = min(valid)
        route = ids[vehicle]
        frames = sorted(t for t in route if start<t<= (200 if key[0]=='U' else start+99))
        if not frames:
            continue
        x,y,u,v = route[start]
        side = y+v-540
        check = key[0]=='U' and abs(side)>=10
        event = ''
        if check:
            for i in frames:
                _,a,_,b = route[i]
                if (a+b-540)*side<=0:
                    event=i
                    break
        actual.append(dict(seq=key,vehicle=vehicle,start=start,end=frames[-1],n=len(frames),
                           line_eligible=int(check),gt=event))
    summary = dict(seq=key,split='dev' if key in DEV else 'held',targets=len(ids),
                   rejected=len(ids)-len(potential),single=len(potential)-len(actual),
                   eligible=len(actual),scored=sum(x['n'] for x in actual),
                   line_eligible=sum(x['line_eligible'] for x in actual),
                   crossings=sum(x['gt']!='' for x in actual))
    return summary,actual


def compare(folder,expected,items):
    def sort(rows):
        return {(r['seq'],str(r['vehicle'])):tuple(str(r[k]) for k in
                ['start','end','n','line_eligible','gt']) for r in rows}
    tracks = read(folder/'tracks.csv')
    reference = sort(items)
    for method in set(x['method'] for x in tracks):
        group = [r for r in tracks if r['method']==method]
        assert len(group)==len(reference) and sort(group)==reference,method
    lookup = {x['seq']:x for x in expected}
    for r in read(folder/'manifest.csv'):
        for k in ('split','targets','rejected','single','eligible','scored'):
            assert r[k]==str(lookup[r['seq']][k]),(r['seq'],k)
    print(len(expected),'段视频、',len(items),'条轨迹的首框、分母和参考事件与原标注一致。')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,default=BASE)
    p.add_argument('--inventory',type=Path)
    a = p.parse_args()
    expected,items = [],[]
    for key in sorted(ALL):
        stat,part = audit(a.data,key)
        expected.append(stat)
        items.extend(part)
    if a.inventory:
        a.inventory.mkdir(parents=True,exist_ok=True)
        save(a.inventory/'coverage.csv',expected)
        save(a.inventory/'references.csv',items)
    else:
        compare(a.output,expected,items)
