"""[INPUT] 已封存的逐帧预测、全量参考和忽略区。两端帧号从 0 开始。
[OUTPUT] 每帧关联、每条参考轨迹的命中与身份、越线和遮挡后的保持情况。
[POS] 与跟踪器分开。评分不产生或修正预测，匹配失败不能从分母剔除。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import base64
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from auto_track import overlap


def assign(scores,good):
    """优先最大化配对个数，同数再最大化总重叠。"""
    val=np.where(good,scores+min(good.shape)+1,0.)
    ii,jj=linear_sum_assignment(val,maximize=True)
    return [(int(i),int(j)) for i,j in zip(ii,jj) if good[i,j]]


def events(frames,line=270):
    """取每个编号的第一次过线。起点恰在线上时等到初次离线后再定方向。"""
    track={}
    fired=set()
    for i,rows in enumerate(frames):
        for r in rows:
            k,x,y,u,v=r[:5]
            side=(y+v)*.5-line
            if k in fired:
                continue
            if k not in track:
                if side:
                    track[k]=1 if side>0 else -1
            elif track[k]*side<=0:
                fired.add(k)
                yield [k,i,-track[k],x,u]


def line_score(a,b,win=3):
    scores=np.zeros((len(a),len(b)))
    for i,(_,t,d,x,u) in enumerate(a):
        for j,(_,s,e,y,v) in enumerate(b):
            if d!=e or abs(t-s)>win:
                continue
            h=max(0,min(u,v)-max(x,y))/(max(u,v)-min(x,y))
            if h>=.5:
                scores[i,j]=.5*(h+1-abs(t-s)/(win+1))
    return assign(scores,scores>0)


def zero_weight(truth):
    w,h=truth['image_size']
    if truth['seq'][0]=='U':
        mask=np.zeros((h,w),np.uint8)
        for x,y,u,v in truth['ignore']:
            mask[max(0,round(y)):round(v),max(0,round(x)):round(u)]=1
        def get_mask(t):
            return mask
    else:
        def get_mask(t):
            packed=np.frombuffer(base64.b64decode(truth['ignore'][t]),np.uint8)
            return np.unpackbits(packed,count=w*h).reshape(h,w)
    return get_mask


def ignored(mask,frame,rows,banned):
    """仅排除未匹配、与任何参考均未达门限且超过一半落在忽略区的框。"""
    if len(rows)==len(banned):
        return []
    img=mask(frame)
    h,w=img.shape
    excluded=[]
    for j,p in enumerate(rows):
        if j in banned:
            continue
        x,y,u,v=(round(b) for b in p[1:5])
        cut=img[max(0,y):min(h,max(0,v)),max(0,x):min(w,max(0,u))]
        if cut.size>0 and np.count_nonzero(cut)*2>cut.size:
            excluded.append(j)
    return excluded


def recovery(refs,hits):
    """遮挡至少连续三帧后完全可见。要求从遮挡前紧邻的清晰帧接回同一编号。"""
    prior=None
    count=0
    before=None
    for t,occ in refs:
        if prior!=t-1:
            count=0
            before=None
        if occ in (1,2):
            count+=1
        else:
            if occ==0 and count>=3:
                now=hits.get(t)
                last=hits.get(before)
                yield [t,count,int(now is not None),before,int(last is not None and last==now)]
            count=0
            before=t if occ==0 else None
        prior=t


def evaluate(truth,frames,details=False,override=None):
    ua=truth['seq'].startswith('U')
    labels=truth['labels']
    assert len(labels)==len(frames)
    mask=zero_weight(truth)
    ids=defaultdict(list)
    hits=defaultdict(dict)
    preds=set()
    valid_pairs=Counter()
    nref=raw=matched=extra=small=smallok=0
    total_iou=0.
    audit=[]
    for t,(ref,rows) in enumerate(zip(labels,frames)):
        assert len({r[0] for r in rows})==len(rows)
        nref+=len(ref)
        raw+=len(rows)
        for r in ref:
            ids[r[0]].append((t,r[-1]))
        if override is None:
            gt=np.asarray([r[1:5] for r in ref],float).reshape(-1,4)
            pred=np.asarray([r[1:5] for r in rows],float).reshape(-1,4)
            ious=overlap(gt,pred)
        else:
            ious=override(t,ref,rows)
        assert ious.shape==(len(ref),len(rows))
        good=ious>=.50
        pairs=assign(ious,good)
        matched+=len(pairs)
        total_iou+=sum(float(ious[i,j]) for i,j in pairs)
        ii,jj=np.nonzero(good)
        for i,j in zip(ii,jj):
            valid_pairs[ref[i][0],rows[j][0]]+=1
        skip=ignored(mask,t,rows,set(jj))
        extra+=len(skip)
        for j,r in enumerate(rows):
            if j not in skip:
                preds.add(r[0])
        chosen={i for i,j in pairs}
        for i,r in enumerate(ref):
            if min(r[3]-r[1],r[4]-r[2])<24:
                small+=1
                smallok+=int(i in chosen)
        for i,j in pairs:
            hits[ref[i][0]][t]=rows[j][0]
        if details:
            audit.append(dict(g=[r[0] for r in ref],p=[r[0] for r in rows],
                              ignore=[rows[j][0] for j in skip],
                              pairs=[[ref[i][0],rows[j][0],round(float(ious[i,j]),6)] for i,j in pairs],
                              eligible=[[ref[i][0],rows[j][0]] for i,j in zip(ii,jj)]))
    # 一对一整段身份映射。权重是两编号空间重叠达标的帧数。
    gtmap={k:i for i,k in enumerate(sorted(ids))}
    pdmap={k:i for i,k in enumerate(sorted(preds))}
    affinity=np.zeros((len(ids),len(preds)),dtype=np.int64)
    for (a,b),cnt in valid_pairs.items():
        affinity[gtmap[a],pdmap[b]]=cnt
    rr,cc=linear_sum_assignment(affinity,maximize=True)
    idtp=int(affinity[rr,cc].sum())
    tracks=[]
    rec=[]
    switches=0
    for ident,observed in sorted(ids.items()):
        assigned=hits[ident]
        sequence=list(assigned.values())
        swaps=sum(a!=b for a,b in zip(sequence,sequence[1:]))
        switches+=swaps
        best=max(Counter(sequence).values(),default=0)
        first=observed[0][0]
        tracks.append(dict(vehicle=ident,first=first,last=observed[-1][0],n=len(observed),
                           visible=len(sequence),same=best,changes=swaps,
                           delay=min(assigned)-first if assigned else None))
        if not ua:
            rec.extend([[ident,*r] for r in recovery(observed,assigned)])
    base=dict(videos=1,frames=len(frames),gt=nref,raw=raw,ignored=extra,tp=matched,
              fp=raw-extra-matched,fn=nref-matched,idtp=idtp,ids=switches,objects=len(ids),
              found=sum(r['visible']>0 for r in tracks),
              across80=sum(5*r['same']>=4*r['n'] for r in tracks),
              entering=sum(r['first']>0 for r in tracks),
              enter_hit=sum(r['first']>0 and r['visible']>0 for r in tracks),
              prompt3=sum(r['delay'] is not None and r['delay']<=2 for r in tracks),
              tiny=small,tiny_tp=smallok,matched_iou=round(total_iou,7),
              occ=len(rec),again=sum(r[3] for r in rec),
              before=sum(r[4] is not None for r in rec),reid=sum(r[5] for r in rec))
    lines={}
    if ua:
        a,b=list(events(labels)),list(events(frames))
        for lag in (0,3,5):
            links=line_score(a,b,lag)
            base.update({f'line{lag}':len(links)})
            lines[str(lag)]=links
        lines.update(truth=a,reported=b)
        base.update(reference=len(a),alarms=len(b))
    else:
        base.update(line0=0,line3=0,line5=0,reference=0,alarms=0)
    assert 0<=idtp<=matched<=min(nref,raw-extra)
    return base,dict(vehicles=tracks,events=lines,occlusion=rec,audit=audit) if details else None


def div(a,b):
    return a/b if b else 0.


def combine(rows):
    from math import fsum
    fields=[k for k in rows[0] if k not in ('seq','method','split','dataset','mode')]
    r={k:fsum(t[k] for t in rows) if k=='matched_iou' else sum(t[k] for t in rows) for k in fields}
    den=r['gt']+r['raw']-r['ignored']
    return dict(**r,precision=div(r['tp'],r['tp']+r['fp']),recall=div(r['tp'],r['gt']),
                f1=div(2*r['tp'],den),idf1=div(2*r['idtp'],den),
                mota=1-div(r['fp']+r['fn']+r['ids'],r['gt']),
                raw_precision=div(r['tp'],r['raw']),tinyrec=div(r['tiny_tp'],r['tiny']),
                at80=div(r['across80'],r['objects']),
                **{'event'+str(t):div(2*r['line'+str(t)],r['reference']+r['alarms']) for t in (0,3,5)})
