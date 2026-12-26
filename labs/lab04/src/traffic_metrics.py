"""[INPUT] 逐帧得分文件、原始视频清单和固定的主次指标规则。
[OUTPUT] 按固定顺序累加，生成逐车、逐视频、越线、重叠和配对复核表。
[POS] 仅使用 Python 标准库。可从随附的逐帧记录复核，不需要模型和视频。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import random
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]/'outputs/real'
OLD = 'perspective'
TOL = (0,3,5)
RECOVERY = 'split seq method vehicle kind last_before first_after duration first_iou first_ok within5_ok complete5'.split()


def ordered_sum(values):
    """按原始记录顺序逐项相加，复现 Python 3.9 导出的十位有效数字。"""
    total = 0
    for value in values:
        total += value
    return total


def mean(x):
    return ordered_sum(x)/len(x) if x else None


def div(a,b):
    return a/b if b else None


def save(path,rows,fields=None):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,'.10g') if isinstance(v,float) else v for k,v in row.items()})


def read(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def combine(work,root,methods,keys=None):
    root.mkdir(parents=True,exist_ok=True)
    (root/'frames').mkdir(exist_ok=True)
    records = []
    if not keys:
        keys = [p.stem for p in sorted((work/methods[0]).glob('*.json'))]
    for name in methods:
        framefile = root/'frames'/(name+'.csv.gz')
        with framefile.open('wb') as f, gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='',compresslevel=7) as gz:
            for k,key in enumerate(sorted(keys)):
                folder = work/name
                meta = json.loads((folder/(key+'.json')).read_bytes())
                assert meta['seq']==key and meta['method']==name
                data = (folder/(key+'.csv.gz')).read_bytes()
                assert hashlib.sha256(data).hexdigest() == meta.pop('output_sha256')
                head,rows = gzip.decompress(data).split(b'\n',1)
                if not k:
                    gz.write(head+b'\n')
                gz.write(rows)
                records.append(meta)
    save(root/'manifest.csv',records)


def cycle(rows):
    """在连续原始帧中识别大面积重叠的结束时刻与标注空缺。"""
    n = 0
    for j,(prior,now) in enumerate(zip(rows,rows[1:]),1):
        if prior['overlap']>=.25:
            n += 1
        else:
            n = 0
        t = now['frame']
        gap = t-prior['frame']-1
        if gap:
            yield j,'gap',gap
            n = 0
        elif n>=3 and now['overlap']<.25:
            yield j,'overlap',n


def matches(gt,reported,tolerance):
    tp = int(gt is not None and reported is not None and abs(gt-reported)<=tolerance)
    return tp,int(reported is not None)-tp,int(gt is not None)-tp


def first_cross(rows):
    pos = lambda r,prefix:(r[prefix+'y']+r[prefix+'v'])*.5-270
    side = pos(rows[0],'g')
    if abs(side)<5:
        return 0,None,None
    def at(prefix):
        for r in rows[1:]:
            if r[prefix+'v']>r[prefix+'y'] and side*pos(r,prefix)<=0:
                return r['frame']
        return None
    return 1,at('g'),at('p')


def examine(rows,split,key,method,vehicle,events,episodes):
    seed,*later = rows
    assert len(later) and seed['seed']==1 and not any(x['seed'] for x in later)
    score = [r['iou'] for r in later]
    start = seed['frame']
    row = dict(split=split,seq=key,method=method,vehicle=vehicle)
    eligible,gt,alarm = first_cross(rows) if key[0]=='U' else (0,None,None)
    if key[0]=='U':
        events.append(dict(**row,eligible=eligible,reference=gt,reported=alarm,
                           signed_error=alarm-gt if gt is not None and alarm is not None else None))
    streak = longest = wrong = missed = 0
    prev = start
    for r in later:
        assert r['frame']>prev
        if r['rival_iou']>max(.5,r['iou']):
            wrong += 1
            streak = streak+1 if r['frame']==prev+1 else 1
            longest = max(longest,streak)
        else:
            streak = 0
        if r['pv']<=r['py']:
            assert r['iou']==0
            missed += 1
        prev = r['frame']
    for j,kind,duration in cycle(rows):
        first = rows[j]['frame']
        window = [r['iou'] for r in rows[j:j+5] if r['frame']<first+5]
        episodes.append(dict(**row,kind=kind,last_before=rows[j-1]['frame'],first_after=first,
                             duration=duration,first_iou=window[0],first_ok=int(window[0]>=.5),
                             within5_ok=int(max(window)>=.5),complete5=int(len(window)==5)))
    row.update(start=start,end=prev,n=len(later),init_iou=seed['iou'],iou=mean(score),
               ge50=sum(x>=.5 for x in score),total_iou=ordered_sum(score),wrong=wrong,
               max_wrong=longest,sustained=int(longest>=3),missing=missed,
               line_eligible=eligible,gt=gt,alarm=alarm)
    for label,fn in [('high',lambda r:r['overlap']>=.25),
                     ('early',lambda r:r['frame']-start<=10),
                     ('middle',lambda r:10<r['frame']-start<=30),
                     ('late',lambda r:r['frame']-start>30)]:
        group = [r['iou'] for r in later if fn(r)]
        row[label+'_n'] = len(group)
        row[label+'_sum'] = ordered_sum(group)
    return row


def summarize(rows):
    def total(col):
        return ordered_sum(x[col] for x in rows)
    ans = dict(tracks=len(rows),scored=total('n'),track_iou=mean([x['iou'] for x in rows]),
               median_iou=statistics.median([x['iou'] for x in rows]) if rows else None,
               frame_iou=div(total('total_iou'),total('n')),success50=div(total('ge50'),total('n')),
               sustained=total('sustained'),wrong=total('wrong'),missing=total('missing'))
    for label in ['high','early','middle','late']:
        count = total(label+'_n')
        ans[label+'_n'] = count
        ans[label+'_iou'] = div(total(label+'_sum'),count)
    long = [r['iou'] for r in rows if r['n']>=30]
    ans.update(long_n=len(long),long_iou=mean(long))
    ans.update(cross_summary(rows,3))
    return ans


def cross_summary(rows,tol):
    items = [matches(r['gt'],r['alarm'],tol) for r in rows if r['line_eligible']]
    tp,fp,fn = map(sum,zip(*items)) if items else (0,0,0)
    return dict(checked=len(items),tp=tp,fp=fp,fn=fn,precision=div(tp,tp+fp),
                recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn))


def verify_row(item,key):
    assert item.pop('seq')==key
    for f,v in item.items():
        if f!='action':
            item[f] = int(v) if f in ['seed','frame','vehicle','rival'] else float(v)
    r = item
    assert 0<=r['rival_iou']<=1 and 0<=r['overlap']<=1
    assert 0<=r['intersection']<=r['union'] and r['union']>0
    assert abs(r['iou']-r['intersection']/r['union'])<2e-9
    assert (r['rival_iou']==0 or r['rival']!=r['vehicle'])
    if key[0]=='U':
        x,y,u,v = (r['g'+c] for c in 'xyuv')
        a,b,c,d = (r['p'+z] for z in 'xyuv')
        inter = max(0,min(u,c)-max(x,a))*max(0,min(v,d)-max(y,b))
        union = (u-x)*(v-y)+(c-a)*(d-b)-inter
        assert abs(r['iou']-inter/union)<2e-8
    return r


def load_complete(root,meta,methods):
    tracks,events,episodes,videos = [],[],[],[]
    common = {}
    for method in methods:
        file = root/'frames'/(method+'.csv.gz')
        with gzip.open(file,'rt',encoding='utf-8',newline='') as f:
            groups = itertools.groupby(csv.DictReader(f),key=lambda row:row['seq'])
            it = iter(groups)
            key,part = next(it,(None,None))
            for record in [x for x in meta if x['method']==method]:
                seq = record['seq']
                split = record['split']
                local = []
                check = hashlib.sha256()
                if seq==key:
                    for target,cells in itertools.groupby(part,key=lambda r:r['vehicle']):
                        data = []
                        for raw in cells:
                            cols = 'seq vehicle frame seed gx gy gu gv overlap'.split()
                            if raw['seed']=='1':
                                cols += 'px py pu pv intersection union'.split()
                            check.update((' '.join(raw[c] for c in cols)+'\n').encode())
                            data.append(verify_row(raw,seq))
                        local.append(examine(data,split,seq,method,int(target),events,episodes))
                    key,part = next(it,(None,None))
                identity = (check.digest(),record['input_sha256'],split,record['source'])
                assert identity==common.setdefault(seq,identity),('输入或首帧不同',seq,method)
                assert len(local)==len(set(r['vehicle'] for r in local))==int(record['eligible'])
                assert len(local)+int(record['single'])+int(record['rejected'])==int(record['targets'])
                result = summarize(local)
                assert result['scored']==int(record['scored'])
                videos.append(dict(split=split,seq=seq,source=record['source'],method=method,
                                   calls=int(record['decoder_calls']),**result))
                tracks.extend(local)
            assert key is None
    return tracks,events,episodes,videos


def comparison(left,right):
    x = {v['seq']:v for v in left if v['tracks']}
    y = {v['seq']:v for v in right if v['tracks']}
    assert x.keys()==y.keys() and x
    def pair(seq):
        a,b = x[seq],y[seq]
        assert a['tracks']==b['tracks']
        return (a['tracks'],(b['track_iou']-a['track_iou'])*a['tracks'],
                b['track_iou']-a['track_iou'],a['tp'],2*a['tp']+a['fp']+a['fn'],
                b['tp'],2*b['tp']+b['fp']+b['fn'])
    tuples = [pair(k) for k in sorted(x)]
    def fold(samples):
        n,diff,eq,ta,da,tb,db = map(ordered_sum,zip(*samples))
        return diff/n,eq/len(samples),2*tb/db-2*ta/da if db and da else None
    rng = random.Random(20261226)
    draws = [fold(rng.choices(tuples,k=len(tuples))) for _ in range(5000)]
    answer = dict(videos=len(x),wins=sum(t[2]>1e-10 for t in tuples),
                  ties=sum(abs(t[2])<=1e-10 for t in tuples),losses=sum(t[2]<-1e-10 for t in tuples))
    for j,(name,value) in enumerate(zip(['track','video','f1'],fold(tuples))):
        sample = sorted(d[j] for d in draws if d[j] is not None)
        def quantile(q):
            if not sample:
                return None
            a = q*(len(sample)-1)
            return sample[math.floor(a)]*(1-a%1)+sample[math.ceil(a)]*(a%1)
        answer.update({name+'_gain':value,name+'_lo':quantile(.025),name+'_hi':quantile(.975),
                       name+'_valid':len(sample)})
    return answer


def produce(root,destination):
    meta = read(root/'manifest.csv')
    methods = list(dict.fromkeys(x['method'] for x in meta))
    keys = [x['seq'] for x in meta if x['method']==methods[0]]
    assert len(keys)==len(set(keys))
    for name in methods:
        assert [x['seq'] for x in meta if x['method']==name]==keys
    tracks,events,episodes,videos = load_complete(root,meta,methods)
    summaries,lines,recovered,paired = [],[],[],[]
    for split,kind in sorted(set((x['split'],x['seq'][0]) for x in videos)):
        for method in methods:
            tag = dict(split=split,dataset='UA-DETRAC' if kind=='U' else 'KITTI-MOTS',method=method)
            def pick(items,m=method):
                return [x for x in items if x['split']==split and x['seq'][0]==kind and x['method']==m]
            group = pick(tracks)
            sample = pick(videos)
            active = [v['track_iou'] for v in sample if v['tracks']]
            summaries.append(dict(**tag,videos=len(sample),active=len(active),video_iou=mean(active),
                                  calls=sum(v['calls'] for v in sample),**summarize(group)))
            if kind=='U':
                for t in TOL:
                    lines.append(dict(**tag,tolerance=t,**cross_summary(group,t)))
            for test in ['gap','overlap']:
                subset = [x for x in pick(episodes) if x['kind']==test]
                complete = [x for x in subset if x['complete5']]
                recovered.append(dict(**tag,kind=test,episodes=len(subset),
                                      tracks=len(set((x['seq'],x['vehicle']) for x in subset)),
                                      first_iou=mean([x['first_iou'] for x in subset]),
                                      first_ok=sum(x['first_ok'] for x in subset),
                                      within5_ok=sum(x['within5_ok'] for x in subset),
                                      complete5=len(complete),
                                      complete5_ok=sum(x['within5_ok'] for x in complete)))
            if method!=OLD and OLD in methods:
                paired.append(dict(**tag,baseline=OLD,**comparison(pick(videos,OLD),sample)))
    for name,rows in [('tracks',tracks),('videos',videos),('summary',summaries),
                      ('crossings',events),('lines',lines),('recoveries',recovered),('paired',paired)]:
        if rows:
            save(destination/(name+'.csv'),rows)
    save(destination/'episodes.csv',episodes,RECOVERY)
    print('复核完成',len(keys),'段，',len(methods),'种方法，',
          len(tracks)//len(methods),'条轨迹，',sum(x['n'] for x in tracks)//len(methods),'个评分时刻/方法。')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description='汇总或复核实验四的交通视频结果')
    cli.add_argument('--work',type=Path,help='分片评测记录。省略则直接复核已有表')
    cli.add_argument('--output',type=Path,default=BASE)
    cli.add_argument('--methods',nargs='+',default=['perspective','flow','refresh','no_detector','identity'])
    cli.add_argument('--keys',nargs='+')
    args = cli.parse_args()
    if args.work:
        combine(args.work,args.output,args.methods,args.keys)
        produce(args.output,args.output)
    else:
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            produce(args.output,tmp)
            for item in tmp.iterdir():
                assert item.read_bytes()==(args.output/item.name).read_bytes(),item.name
            print('所有汇总表与逐帧记录一致。')
