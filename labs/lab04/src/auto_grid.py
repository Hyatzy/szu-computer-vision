"""[INPUT] 仅开发组的无标签候选、光流、参数清单和单独的评分缓存。
[OUTPUT] 逐个配置重新生成预测，再按两种场景复算在线和录像对照。
[POS] 复现 69 组在线和 54 组事后参数。不能指定保留组或追加组。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
import argparse
import math
from auto_detect import DEV,load
from auto_motion import read_moves
from auto_fuse import fuse
from auto_score import evaluate,combine
from auto_track import Params,run,refine
from traffic_data import ROOT,table
from traffic_metrics import save

DATA=ROOT/'outputs/auto'
MERGED={'both':('m1280','m960f',.56),'ln':('m1600','n',.56),
        'mn':('m1280','n',.56),'mn75':('m1280','n',.75)}


def source_folder(root,code):
    if code=='n':
        return root.parent/'real/proposals'
    if code=='m1280':
        return root/'records/medium'
    return root/'records/development'/code


def get(root,name,key):
    if name not in MERGED:
        packet=load(source_folder(root,name)/(key+'.json.gz'))
        assert packet['seq']==key
        return packet['images_sha256'],packet['boxes']
    a,b,w=MERGED[name]
    x,one=get(root,a,key)
    y,two=get(root,b,key)
    assert x==y and len(one)==len(two)
    return x,[fuse(m,n,w) for m,n in zip(one,two)]


def clip(frames,parameters):
    p=parameters
    if not int(p['length']):
        return frames
    history=defaultdict(list)
    for rows in frames:
        for item in rows:
            history[item[0]].append(item[5])
    peak=float(p['peak'])
    mean=float(p['mean'])
    margin=float(p['margin'])
    kept={k for k,v in history.items() if max(v)>=peak and sum(v)/len(v)>=mean}
    raw=[[r for r in rows if r[0] in kept and r[5]>=margin] for rows in frames]
    return refine(raw,int(p['length']),peak,int(p['gap']),float(p['smooth']))


def params(p):
    return Params(**{field.name:field.type(p[field.name]) for field in fields(Params)})


def verify(prior,actual,prefix=''):
    for k,v in actual.items():
        assert math.isclose(float(prior[prefix+k]),v,rel_tol=1.e-8,abs_tol=1.e-8),(k,v,prior[prefix+k])


def check(root,truth,stage,restrict):
    file=root/'development'/(stage+'.csv')
    plan=table(file)
    cases=defaultdict(list)
    for item in plan:
        if restrict and item['source'] not in restrict:
            continue
        cases[item['source']].append(item)
    ref={k:load(truth/(k+'.json.gz')) for k in DEV}
    moves={k:read_moves(root/'records/moves'/(k+'.npz'),ref[k]['images_sha256']) for k in DEV}
    for name,rows in cases.items():
        candidates={}
        for k in DEV:
            sha,boxes=get(root,name,k)
            assert sha==ref[k]['images_sha256']
            candidates[k]=boxes
        previous=None
        for spec in rows:
            config=params(spec)
            if config!=previous:
                tracks={k:run(candidates[k],params=config,moves=moves[k] if config.flow else None) for k in DEV}
                previous=config
            result=dict(spec)
            for group in ('UK' if stage=='offline' else spec['env']):
                counts=[]
                for k in DEV:
                    if k[0]==group:
                        sequence=clip(tracks[k],spec) if stage=='offline' else tracks[k]
                        counts.append(evaluate(ref[k],sequence)[0])
                measured=combine(counts)
                head=group+'_' if stage=='offline' else ''
                verify(spec,measured,head)
                result.update({head+k:v for k,v in measured.items()})
            yield result
        print(stage,name,len(rows),'行全部一致。',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='只在开发组复算选型表。需要完整工程和开发组评分缓存。')
    ap.add_argument('--results',type=Path,default=DATA)
    ap.add_argument('--truth',type=Path,required=True)
    ap.add_argument('--stage',nargs='+',choices=['base','association','offline'],default=['base','association','offline'])
    ap.add_argument('--source',nargs='+')
    ap.add_argument('--output',type=Path,default=ROOT/'runs/grid')
    a=ap.parse_args()
    if not __debug__:
        ap.error('请关闭 Python 的优化模式')
    a.output.mkdir(exist_ok=True,parents=True)
    for stage in a.stage:
        rows=list(check(a.results,a.truth,stage,a.source))
        if rows:
            save(a.output/(stage+'.csv'),rows)
