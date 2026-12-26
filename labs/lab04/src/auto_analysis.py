"""[INPUT] 视频级计数、车辆轨迹、开发对照与源片天气字段。
[OUTPUT] 开发排序、同段配对重抽结果、分组检出率与课程质心对照表。
[POS] 离线分析，不写入预测或更改评测规则。只使用 Python 标准库。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import math
import random
from collections import defaultdict
from pathlib import Path
from traffic_metrics import read,save

HERE=Path(__file__).resolve().parents[1]/'outputs/auto'


def quotient(x,y):
    return x/y if y else None


def rank(dev):
    values=[]
    for filename in ('base','association'):
        grouped=defaultdict(dict)
        for r in read(dev/(filename+'.csv')):
            key=(r['source'],r['setting'])
            assert r['env'] not in grouped[key]
            grouped[key][r['env']]=r
        for (source,setting),parts in grouped.items():
            assert set(parts)=={'U','K'}
            pair=list(parts.values())
            stats={k:sum(float(p[k]) for p in pair)/2 for k in ('idf1','f1','recall','precision')}
            found=sum(int(p['found'])/int(p['objects']) for p in pair)/2
            score=.50*stats['idf1']+.25*stats['f1']+.15*stats['recall']+.10*found
            values.append(dict(stage=filename,source=source,setting=setting,score=score,
                               found_rate=found,**stats))
    ordered=sorted(values,key=lambda r:-r['score'])
    assert len(ordered)==69
    return ordered


def masks(dev):
    counts=defaultdict(list)
    for row in read(dev/'masks.csv'):
        counts[row['mode']].append(row)
    out=[]
    for k,rows in counts.items():
        assert len(rows)==4 and {r['seq'] for r in rows}=={'K00','K03','K04','K12'}
        total=sum(int(r['gt']) for r in rows)
        out.append(dict(mode=k,gt=total,all_mask_iou=math.fsum(float(r['iou']) for r in rows)/total))
    return sorted(out,key=lambda r:-r['all_mask_iou'])


def compare(a,b):
    """同段共用抽样下标。每次先累加计数，再算差值。"""
    keys=sorted(a)
    assert set(keys)==set(b)
    def pair(k,r):
        if k=='all_mask_iou':
            return float(r['mask_iou_sum']),int(r['gt'])
        return 2*int(r['idtp']),int(r['gt'])+int(r['raw'])-int(r['ignored'])
    kind='all_mask_iou' if next(iter(a.values()))['method']=='mask' else 'idf1'
    items=[(*pair(kind,a[x]),*pair(kind,b[x])) for x in keys]
    def delta(rows):
        x,y,z,w=map(sum,zip(*rows))
        return x/y-z/w if y*w else None
    rnd=random.Random(20261226)
    n=len(items)
    values=[]
    while len(values)<5000:
        score=delta([items[rnd.randrange(n)] for _ in range(n)])
        if score is not None:
            values.append(score)
    values.sort()
    results=[delta([r]) for r in items]
    usable=[x for x in results if x is not None]
    return dict(metric=kind,clips=n,scorable=len(usable),delta=delta(items),
                low=values[124],high=values[4874],
                up=sum(x>1.e-10 for x in usable),down=sum(x< -1.e-10 for x in usable),
                ties=sum(abs(x)<=1.e-10 for x in usable))


def paired(videos):
    groups=defaultdict(lambda:defaultdict(dict))
    for r in videos:
        if r['split']!='dev':
            groups[r['split'],r['dataset']][r['method']][r['seq']]=r
    for (split,ds),methods in groups.items():
        for m,b in (('memory','flow'),('sensitive_memory','sensitive')):
            if m in methods:
                yield dict(split=split,dataset=ds,method=m,baseline=b,**compare(methods[m],methods[b]))
        for name in ['nano','medium','dual','velocity','sensitive','rect']:
            if name not in methods:
                continue
            selected='mask' if name=='rect' else 'flow'
            yield dict(split=split,dataset=ds,method=selected,baseline=name,
                       **compare(methods[selected],methods[name]))


def discovery(vehicles):
    groups=defaultdict(list)
    for r in vehicles:
        if r['method'] in ('rect','mask'):
            continue
        for condition,yes in [('all',True),('initial',int(r['first'])==0),
                              ('new',int(r['first'])>0),('short',int(r['n'])<10),
                              ('long',int(r['n'])>=10)]:
            if yes:
                groups[r['split'],r['dataset'],r['method'],condition].append(r)
    for (split,dataset,method,condition),rows in groups.items():
        delay=sorted(int(r['delay']) for r in rows if r['delay']!='')
        yield dict(split=split,dataset=dataset,method=method,condition=condition,
                   objects=len(rows),found=len(delay),missed=len(rows)-len(delay),
                   at_first=sum(d==0 for d in delay),within3=sum(d<=2 for d in delay),
                   same80=sum(5*int(r['same'])>=4*int(r['n']) for r in rows),
                   perfect=sum(r['same']==r['n'] for r in rows),
                   switched=sum(int(r['changes'])>0 for r in rows))


def weather(videos,inputs):
    m={r['seq']:r['weather'] for r in inputs}
    groups=defaultdict(list)
    for r in videos:
        if r['split']=='held' and r['seq'].startswith('U'):
            groups[m[r['seq']],r['method']].append(r)
    for (name,method),rows in groups.items():
        d={k:sum(int(r[k]) for r in rows) for k in
           'gt raw ignored tp fp idtp ids objects found entering enter_hit tiny tiny_tp reference alarms line3'.split()}
        den=d['gt']+d['raw']-d['ignored']
        yield dict(weather=name,method=method,videos=len(rows),**d,
                   precision=quotient(d['tp'],d['tp']+d['fp']),recall=quotient(d['tp'],d['gt']),
                   idf1=quotient(2*d['idtp'],den),tiny_recall=quotient(d['tiny_tp'],d['tiny']),
                   event3=quotient(2*d['line3'],d['reference']+d['alarms']))


def overall(summary):
    """按车辆和逐帧计数合并。不同视频的编号空间始终独立。"""
    grouped=defaultdict(list)
    for row in summary:
        if row['split']!='dev' and row['method'] not in ('mask','rect'):
            grouped[row['method']].append(row)
    for method,parts in grouped.items():
        assert len(parts)==3
        names='videos frames gt raw ignored tp fp fn idtp ids objects found across80 entering enter_hit prompt3 tiny tiny_tp'
        sums={k:sum(int(r[k])for r in parts) for k in names.split()}
        valid=sums['tp']+sums['fp']
        assert valid==sums['raw']-sums['ignored']
        den=sums['gt']+valid
        yield dict(method=method,**sums,precision=sums['tp']/valid,recall=sums['tp']/sums['gt'],
                   f1=2*sums['tp']/den,idf1=2*sums['idtp']/den,raw_precision=sums['tp']/sums['raw'])


def course(base):
    """运动预测保存于早先的单车实验。仅在两次预测落盘后找首帧质心最近的编号。"""
    path=base.parent/'real/course/positions.csv'
    prior={int(r['source']):(float(r['cx']),float(r['cy'])) for r in read(path)
           if r['test']=='clean' and r['method']=='perspective'}
    observations=read(base/'demo/observations.csv')
    def location(r):
        return (float(r['center_x']),float(r['center_y']))
    first=min(prior)
    ident=min((q for q in observations if int(q['frame'])==0 and q['center_y']),
              key=lambda q:math.dist(prior[first],location(q)))['id']
    for r in observations:
        if r['id']!=ident:
            continue
        frame=int(r['frame'])
        source=frame+first
        x,y=prior[source]
        u,v=location(r)
        yield dict(frame=frame,source=source,id=ident,prior_x=x,prior_y=y,
                   center_x=u,center_y=v,distance=math.dist((x,y),(u,v)))


def main(base,output):
    output.mkdir(exist_ok=True,parents=True)
    v=read(base/'videos.csv')
    use=read(base/'inputs.csv')
    by_key={r['seq']:r for r in use}
    assert len(by_key)==len(use)==81
    for r in v:
        assert all(r[k]==by_key[r['seq']][k] for k in ('split','frames','gt','objects'))
    for name,rows in [('ranking',rank(base/'development')),('mask_selection',masks(base/'development')),
                      ('overall',overall(read(base/'summary.csv'))),('paired',paired(v)),('discovery',discovery(read(base/'vehicles.csv'))),
                      ('weather',weather(v,use)),('course',course(base))]:
        result=list(rows)
        save(output/(name+'.csv'),result)
        print(name,len(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='复算开发选择、配对、天气和发现时间')
    p.add_argument('--results',type=Path,default=HERE)
    p.add_argument('--output',type=Path,default=HERE.parent.parent/'runs/analysis')
    args=p.parse_args()
    main(args.results,args.output)
