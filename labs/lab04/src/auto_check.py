"""[INPUT] 完整工程或仓库附带的配对证据与结果表。
[OUTPUT] 只用 Python 标准库独立核实计数、身份匹配、越线和组别指标。
[POS] 不依赖主评分器、模型、视频、网络或第三方数值库。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
DATA=BASE/'outputs/auto'


def read(file):
    with file.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def cardinality(edges):
    """增广路求二分图的最大配对个数，左右两侧编号可相同。"""
    graph=defaultdict(list)
    for a,b in edges:
        graph[a].append(b)
    match={}
    def grow(a,used):
        for b in graph[a]:
            if b in used:
                continue
            used.add(b)
            if b not in match or grow(match[b],used):
                match[b]=a
                return True
        return False
    return sum(grow(a,set()) for a in graph)


def identity(counts):
    """用最小代价增广路求整段最大重合，不依赖 SciPy。"""
    if not counts:
        return 0
    left=sorted({a for a,b in counts})
    right=sorted({b for a,b in counts})
    if len(left)>len(right):
        return identity({(b,a):v for (a,b),v in counts.items()})
    n,m=len(left),len(right)
    cost=[[-counts.get((a,b),0) for b in right] for a in left]
    u=[0]*(n+1)
    v=[0]*(m+1)
    win=[0]*(m+1)
    for root in range(1,n+1):
        win[0]=root
        seen=[False]*(m+1)
        best=[math.inf]*(m+1)
        back=[0]*(m+1)
        current=0
        while True:
            seen[current]=True
            row=win[current]
            delta=math.inf
            nxt=0
            for k in range(1,m+1):
                if seen[k]:
                    continue
                score=cost[row-1][k-1]-u[row]-v[k]
                if score<best[k]:
                    best[k]=score
                    back[k]=current
                if best[k]<delta:
                    delta=best[k]
                    nxt=k
            for k in range(m+1):
                if seen[k]:
                    u[win[k]]+=delta
                    v[k]-=delta
                else:
                    best[k]-=delta
            current=nxt
            if not win[current]:
                break
        while current:
            prev=back[current]
            win[current]=win[prev]
            current=prev
    return sum(-cost[win[j]-1][j-1] for j in range(1,m+1) if win[j])


def line_check(events,metrics):
    if not events:
        return
    a,b=events['truth'],events['reported']
    assert len({x[0] for x in a})==len(a) and len({r[0] for r in b})==len(b)
    metrics.update(reference=len(a),alarms=len(b))
    for lag in (0,3,5):
        edges=set()
        for i,(_,t,side,x,u) in enumerate(a):
            for j,(_,z,d,y,v) in enumerate(b):
                if side==d and abs(t-z)<=lag and 2*(min(u,v)-max(x,y))>=max(u,v)-min(x,y):
                    edges.add((i,j))
        links=events[str(lag)]
        assert set(map(tuple,links))<=edges
        assert len(links)==len({i for i,j in links})==len({j for i,j in links})==cardinality(edges)
        metrics['line'+str(lag)]=len(links)


def check_one(item):
    audit=item['audit']
    counts=Counter(videos=1,frames=len(audit))
    gt=defaultdict(dict)
    hit=defaultdict(dict)
    weights=Counter()
    ious=[]
    for t,row in enumerate(audit):
        g,p,omit=map(set,(row['g'],row['p'],row['ignore']))
        assert len(g)==len(row['g']) and len(p)==len(row['p'])
        assert len(omit)==len(row['ignore']) and omit<=p
        pairs=row['pairs']
        edges=set(map(tuple,row['eligible']))
        assert all(a in g and b in p-omit for a,b in edges)
        assert len(pairs)==len({x[0]for x in pairs})==len({x[1]for x in pairs})==cardinality(edges)
        weights.update(edges)
        counts['gt']+=len(g)
        counts['raw']+=len(p)
        counts['ignored']+=len(omit)
        counts['tp']+=len(pairs)
        counts['tiny']+=len(row['small'])
        for j,k in enumerate(row['g']):
            gt[k][t]=row['oc'][j] if 'oc' in row else -1
        for a,b,f in pairs:
            assert (a,b) in edges and .5<=f<=1
            counts['tiny_tp']+=int(a in row['small'])
            hit[a][t]=b
            ious.append(f)
    counts['fn']=counts['gt']-counts['tp']
    counts['fp']=counts['raw']-counts['ignored']-counts['tp']
    counts['idtp']=identity(weights)
    counts['objects']=len(gt)
    obs={r['vehicle']:r for r in item['vehicles']}
    assert set(gt)==set(obs)
    for who,ref in gt.items():
        pairs=hit[who]
        ids=list(pairs.values())
        top=max(Counter(ids).values(),default=0)
        first,last=min(ref),max(ref)
        changes=sum(x!=y for x,y in zip(ids,ids[1:]))
        assert obs[who]==dict(vehicle=who,first=first,last=last,n=len(ref),visible=len(ids),
                              same=top,changes=changes,delay=min(pairs)-first if pairs else None)
        counts['ids']+=changes
        counts['found']+=int(bool(ids))
        counts['across80']+=int(top>=.8*len(ref))
        counts['entering']+=int(first>0)
        counts['enter_hit']+=int(first>0 and bool(ids))
        counts['prompt3']+=int(bool(ids) and min(pairs)<first+3)
        for t,q in ref.items():
            if q!=0 or any(ref.get(i)not in(1,2)for i in (t-1,t-2,t-3)):
                continue
            before=t-4
            while ref.get(before) in (1,2):
                before-=1
            counts['occ']+=1
            counts['again']+=int(t in pairs)
            if ref.get(before)==0:
                counts['before']+=1
                counts['reid']+=int(t in pairs and pairs[t]==pairs.get(before))
    line_check(item['events'],counts)
    for key,value in item['counts'].items():
        if key=='matched_iou':
            assert abs(value-math.fsum(ious))<=.00000051*(1+len(ious))
        else:
            assert counts[key]==value,(item['seq'],key,counts[key],value)
    if 'optimal' in item:
        assert len({(r[0],r[1])for r in item['optimal']})==len(item['optimal'])
        assert len({(r[0],r[2])for r in item['optimal']})==len(item['optimal'])
        assert abs(item['mask_iou_sum']-math.fsum(r[3]for r in item['optimal']))<=.000000051*(1+counts['gt'])
    return counts


def verify(root):
    all_records=read(root/'videos.csv')
    cols=defaultdict(Counter)
    totals=defaultdict(float)
    meta={}
    for method in dict.fromkeys(x['method'] for x in all_records):
        with gzip.open(root/'matches'/(method+'.json.gz'),'rt',encoding='utf8')as f:
            evidence=json.load(f)
        rows=[x for x in all_records if x['method']==method]
        assert len(rows)==len(evidence) and set(evidence)=={x['seq'] for x in rows}
        for row in rows:
            seq=row['seq']
            entry=evidence[seq]
            assert entry['seq']==seq
            key=(row['split'],row['dataset'],method)
            fingerprint=(entry['image'],entry['reference'],len(entry['audit']),entry['counts']['gt'])
            assert meta.setdefault(seq,fingerprint)==fingerprint
            cnt=check_one(entry)
            for name in entry['counts']:
                if name!='matched_iou':
                    assert int(row[name])==cnt[name]
            cols[key].update(cnt)
            totals[key]+=entry.get('mask_iou_sum',0)
        print('通过',method,len(rows),'段。',flush=True)
        del evidence
    summaries=read(root/'summary.csv')
    assert len(summaries)==len(cols)
    for row in summaries:
        key=(row['split'],row['dataset'],row['method'])
        c=cols[key]
        for n in c:
            assert c[n]==int(row[n]),(key,n)
        denom=2*c['tp']+c['fp']+c['fn']
        def check(n,x):
            assert abs(float(row[n])-x)<1e-8,(key,n)
        check('f1',2*c['tp']/denom)
        check('idf1',2*c['idtp']/denom)
        check('precision',c['tp']/(c['tp']+c['fp']))
        check('recall',c['tp']/c['gt'])
        if c['reference']+c['alarms']:
            for lag in (0,3,5):
                check('event'+str(lag),2*c['line'+str(lag)]/(c['reference']+c['alarms']))
        if row['all_mask_iou']:
            check('all_mask_iou',totals[key]/c['gt'])
    print('核对完成。',len(meta),'个视频，',sum(v[2] for v in meta.values()),'帧。')


if __name__=='__main__':
    p=argparse.ArgumentParser(description='仅用标准库核对自动跟踪分数')
    p.add_argument('--results',type=Path,default=DATA)
    p.add_argument('--full',action='store_true',help='完整工程中另核对协议与模型摘要')
    a=p.parse_args()
    if not __debug__:
        p.error('请关闭 Python 的优化模式')
    if a.full:
        for name in ('automatic.sha256','segmentation.sha256','memory.sha256'):
            for line in (BASE/name).read_text(encoding='utf8').splitlines():
                h,f=line.split('  ')
                assert hashlib.sha256((BASE/f).read_bytes()).hexdigest()==h,f
    verify(a.results)
