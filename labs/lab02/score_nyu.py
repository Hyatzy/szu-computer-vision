"""[INPUT] 固定的两种校准分支、相机原始预测和 NYU 官方测试列表。
[OUTPUT] 各图误差、按房间汇总的成对差异、去重、稀疏参照及推理次数对照。
[POS] 只负责评价。模型选择与训练止于 calibrator.py。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from calibrator import batchify, fix, load_small, restore, SEED
from nyu_eval import NYU, opened, depth, cached, splits, room, write
from multiscene import METHODS, OUT, metrics, pool

def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def fit_scale(folder):
    # 全图像素均值再逐图等权。场景的卷尺读数不参与此处运算。
    d8={r['method']:float(r['k']) for r in table(OUT/'depth8_factors.csv')}
    vals=[]
    with opened(folder) as h:
        for j in splits(folder)['train']:
            z=depth(h,j)
            mask=(z>0)&np.isfinite(z)
            q=cached(folder,j)
            vals.append([np.mean(np.log(z[mask]/a[mask])) for a in q])
    k=np.exp(np.mean(vals,axis=0))
    result=[dict(method=m,source_depth8=d8[m],source_nyu=k[i]) for i,m in enumerate(METHODS)]
    write(NYU/'scales.csv',result)
    return result


def models(only=None,directory=NYU):
    cfg=json.loads((directory/'config.json').read_text())
    return {mode:[restore(mode,directory/f'{mode}_{s}.npz') for s in cfg['seeds']]
            for mode in cfg['modes'] if only is None or mode==only}


@torch.no_grad()
def corrected(nets,small,predictions):
    x=batchify([small])
    maps={}
    for mode,group in nets.items():
        changes=[net(x)[1][0,0].numpy() for net in group]
        ratio=np.mean(changes,axis=0)
        h,w=predictions.shape[1:]
        delta=cv2.resize(ratio,(w,h),interpolation=cv2.INTER_LINEAR)
        base=predictions[0] if mode=='single' else np.exp(np.log(predictions[[0,2,4]]).mean(axis=0))
        maps[mode]=base*np.exp(delta)
    return maps


def sparse(truth,pred):
    # 不寻找最合适的点。九个位置为 3×3 等面积块的中心。
    h,w=truth.shape
    ix=np.floor((np.arange(3)+.5)*w/3).astype(int)
    iy=np.floor((np.arange(3)+.5)*h/3).astype(int)
    ys,xs=np.meshgrid(iy,ix,indexing='ij')
    refs=np.asarray(truth[ys,xs]).reshape(-1)
    raw=np.asarray(pred[ys,xs],float).reshape(-1)
    if not np.all((refs>0)&np.isfinite(refs)):
        return {}
    rest=(truth>0)&np.isfinite(truth)
    rest[ys,xs]=False
    result={}
    for name,ids in [('same_mask',[]),('one',[4]),('five',[0,2,4,6,8]),('nine',range(9))]:
        k=np.median(refs[list(ids)]/raw[list(ids)]) if len(ids) else 1.
        result[name]=dict(k=k,**metrics(truth[rest],pred[rest]*k))
    return result


def score_image(truth,proposals,common):
    out=[]
    mask=np.isfinite(truth)&(truth>0)
    for name,p in proposals.items():
        out.append(dict(**common,method=name,n=int(mask.sum()),**metrics(truth[mask],p[mask])))
    return out


def score(folder):
    fix(SEED)
    config=fit_scale(folder)
    test=splits(folder)['test']
    training=set(splits(folder)['train'])
    assert training.isdisjoint(test)
    net=models()
    matches={r['room'] for r in table(NYU/'overlap.csv')}
    allrows=[];sensors=[];anchored=[]
    with opened(folder) as h:
        for i,j in enumerate(test):
            ner=room(h,j)
            record=dict(idx=j,room=ner,shared=int(ner in matches))
            p=cached(folder,j)
            methods={}
            for a,c in zip(p,config):
                name=c['method']
                methods[name]=a
                methods[name+'_d8']=a*float(c['source_depth8'])
                methods[name+'_nyu']=a*float(c['source_nyu'])
            methods['ensemble']=np.exp(np.log(p[[0,2,4]]).mean(axis=0))
            methods.update(corrected(net,load_small(folder,j),p))
            # 全帧方案产生预测后，才读取这一帧的两种参考深度。
            ref=depth(h,j)
            allrows.extend(score_image(ref,methods,record))
            sensor=depth(h,j,'rawDepths')
            sensors.extend(score_image(sensor,{k:methods[k] for k in
                ('square768','square640_flip_d8','rect768_flip_d8','single','fusion')},record))
            for name,stats in sparse(ref,p[0]).items():
                anchored.append(dict(**record,method=name,**stats))
            if (i+1)%50==0 or i==len(test)-1:
                print('已评分',i+1,'/',len(test),flush=True)
    assert len(allrows)==len(test)*18
    write(NYU/'per_image.csv',allrows)
    write(NYU/'raw_sensor.csv',sensors)
    if anchored:
        write(NYU/'anchor.csv',anchored)
    summarize()


def paired(group,baseline):
    lookup={r['idx']:float(r['mae']) for r in baseline}
    room_names=sorted({r['room'] for r in group})
    index={k:i for i,k in enumerate(room_names)}
    assert {r['idx'] for r in group}==set(lookup) and len(group)==len(lookup)
    delta=np.array([float(r['mae'])-lookup[r['idx']] for r in group])
    owner=np.array([index[r['room']] for r in group])
    sums=np.bincount(owner,weights=delta)
    counts=np.bincount(owner)
    # 房间整组有放回重抽，保留帧内与同一房间内相关性。
    sample=np.random.default_rng(SEED).integers(0,len(counts),size=(3000,len(counts)))
    samples=sums[sample].sum(axis=1)/counts[sample].sum(axis=1)
    lo,hi=np.quantile(samples,[.025,.975])
    return dict(improved=int((delta<0).sum()),diff=delta.mean(),lo=lo,hi=hi,
                rooms=len(counts),room_gain=int((sums<0).sum()),room_diff=np.mean(sums/counts))


def summarize():
    result=[]; tradeoffs=[]
    for label,path,raw in [('filled','per_image','square768'),
                           ('raw','raw_sensor','square768'),('anchors','anchor','same_mask')]:
        if not (NYU/(path+'.csv')).exists():
            continue
        fields=table(NYU/(path+'.csv'))
        for split in ('all','disjoint'):
            part=[x for x in fields if split=='all' or x['shared']=='0']
            assert part
            baseline=[r for r in part if r['method']==raw]
            if label in ('filled','raw'):
                one=[r for r in part if r['method']=='single']
                five=[r for r in part if r['method']=='fusion']
                tradeoffs.append(dict(reference=label,subset=split,images=len(one),
                    method='fusion',baseline='single',**paired(five,one)))
            for name in dict.fromkeys(x['method'] for x in part):
                items=[r for r in part if r['method']==name]
                converted=[{k:float(r[k]) for k in ('mae','absrel','rmse','delta1','bias','within20','over')}
                           for r in items]
                row=dict(reference=label,subset=split,method=name,images=len(items),
                        **pool(converted),**paired(items,baseline))
                result.append(row)
                if split=='all':
                    print(label,name,len(items),'MAE, AbsRel, δ1',
                        *[round(float(row[k]),4) for k in ('mae','absrel','delta1')])
    write(NYU/'metrics.csv',result)
    if tradeoffs:
        write(NYU/'tradeoff.csv',tradeoffs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='重算 NYU 指标或仅从逐图数表汇总')
    parser.add_argument('folder',type=Path,nargs='?')
    parser.add_argument('--summary-only',action='store_true')
    opts=parser.parse_args()
    if opts.summary_only:
        summarize()
    else:
        if not opts.folder:
            parser.error('请传入 NYU MAT 所在目录')
        score(opts.folder)
