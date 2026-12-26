"""[INPUT] YOLO26 的逐帧候选和无标签光流。不会加载参考框、掩膜或编号。
[OUTPUT] 独立方法的全段预测轨迹。每段视频均从空状态开始。
[POS] 标签只交给另一个进程评分。为视频程序和复现实验提供同一组参数。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import hashlib
from dataclasses import asdict,replace
from pathlib import Path
from auto_detect import PARTS,load,dump
from auto_motion import read_moves
from auto_track import Params,run

# 在开发片段确定。检测器和关联参数分别对照。
FIXED=Params(.12,.32,.42,2,10,.52,.22,.68,0,1.12)
OPEN=Params(.075,.19,.27,2,12,.5,.205,.72,0,1.12)
METHODS={
    'nano':('nano','greedy',None),
    'medium':('medium','greedy',None),
    'dual':('joint','greedy',None),
    'velocity':('joint','online',replace(FIXED,flow=0.)),
    'flow':('joint','online',FIXED),
    'sensitive':('medium','online',OPEN),
}


def predict(record,method,moves=None):
    kind,mode,p=METHODS[method]
    if p is None or not p.flow:
        moves=None
    tracks=run(record['boxes'],mode,p,moves=moves)
    assert len(tracks)==len(record['boxes'])
    return dict(seq=record['seq'],images_sha256=record['images_sha256'],method=method,detector=kind,
                params=asdict(p) if p is not None else dict(score=.25,min_iou=.30,nms=.75),
                tracks=tracks)


def generate(seq,folders,motion,methods,output):
    prepared={}
    moves=None
    digest=None
    for name in methods:
        kind,_,params=METHODS[name]
        file=folders[kind]/(seq+'.json.gz')
        if kind not in prepared:
            prepared[kind]=load(file)
        record=prepared[kind]
        assert record['seq']==seq and digest in (None,record['images_sha256'])
        digest=record['images_sha256']
        if params and params.flow and moves is None:
            moves=read_moves(motion/(seq+'.npz'),digest)
        result=predict(record,name,moves)
        result['detections_sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
        folder=output/name
        folder.mkdir(exist_ok=True,parents=True)
        dump(result,folder/(seq+'.json.gz'))
    print(seq,len(record['boxes']),len(methods),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='从空状态自动发现并跟踪车辆')
    for k in ('medium','nano','joint','motion','output'):
        ap.add_argument('--'+k,type=Path)
    ap.add_argument('--split',choices=PARTS,default='dev')
    ap.add_argument('--keys',nargs='+',choices=PARTS['all'])
    ap.add_argument('--methods',nargs='+',default=list(METHODS),choices=METHODS)
    args=ap.parse_args()
    for k in ['output']+[METHODS[x][0] for x in args.methods]:
        if getattr(args,k) is None:
            ap.error('需要 --'+k)
    if any(METHODS[x][2] and METHODS[x][2].flow for x in args.methods) and not args.motion:
        ap.error('需要 --motion')
    for key in args.keys or PARTS[args.split]:
        generate(key,vars(args),args.motion,args.methods,args.output)
