"""[INPUT] 完整包的检测候选、轨迹、课堂片段预测与外部评分缓存。
[OUTPUT] 未发现目标所能匹配到的最大候选框 IoU、空标注帧误报与八个课堂轮廓对照。
[POS] 纯事后核对，禁止将任何参考坐标回送给预测过程。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import ast
from pathlib import Path
import cv2
import numpy as np
from auto_detect import PARTS,load
from auto_track import overlap
from auto_segment import unpack
from auto_analysis import course
from traffic_data import ROOT,table,save_csv

DATA=ROOT/'outputs/auto'


def candidates(truth,base,record):
    for k in PARTS['held']+PARTS['extra']:
        refs=load(truth/(k+'.json.gz'))['labels']
        missed=[r for method in ('flow','sensitive') for r in record[method][k]['vehicles']
                if r['visible']==0]
        if not missed:
            continue
        m=base/'records/medium'
        n=base/'records/nano_extra' if k in PARTS['extra'] else base.parent/'real/proposals'
        bank={name:load(root/(k+'.json.gz'))['boxes'] for name,root in [('medium',m),('nano',n)]}
        for idx in sorted({r['vehicle'] for r in missed}):
            intervals=[(t,r[1:5]) for t,rows in enumerate(refs) for r in rows if r[0]==idx]
            result=dict(seq=k,vehicle=idx,frames=len(intervals),first=intervals[0][0],last=intervals[-1][0])
            for method in ('flow','sensitive'):
                r,=[x for x in record[method][k]['vehicles'] if x['vehicle']==idx]
                result[method+'_hits']=r['visible']
            for name,frames in bank.items():
                scores=[]
                for t,b in intervals:
                    arr=np.asarray(frames[t],float).reshape(-1,6)
                    if len(arr):
                        score=overlap(np.array([b]),arr)[0]
                        scores.append((float(score.max()),t,float(arr[score.argmax(),4])))
                best=max(scores,default=(0,None,None))
                for a,b in zip(('max_iou','at','confidence'),best):
                    result[name+'_'+a]=b
            yield result


def empty(record):
    for m in ('flow','sensitive'):
        for k in PARTS['held']+PARTS['extra']:
            audit=record[m][k]['audit']
            count=[len(f['p'])-len(f['ignore']) for f in audit if not f['g']]
            yield dict(seq=k,method=m,empty_frames=len(count),false_boxes=sum(count),
                       frames_reporting=sum(x>0 for x in count))


def compare(base):
    """仅读取先前写好的轮廓常量，不导入 MobileSAM 或首框跟踪入口。"""
    code=ast.parse((ROOT/'src/adaptive.py').read_text(encoding='utf8'))
    outlines,=[ast.literal_eval(s.value) for s in code.body if isinstance(s,ast.Assign)
               and any(isinstance(t,ast.Name) and t.id=='OUTLINES' for t in s.targets)]
    packet=load(base/'demo/video.json.gz')
    selected=next(course(base))['id']
    prior={int(r['source']):float(r['iou']) for r in table(base.parent/'real/course/iou.csv')
           if r['test']=='clean' and r['method']=='perspective'}
    info=packet['info']
    for t,(x,y,points) in outlines.items():
        gt=np.zeros((info['height'],info['width']),np.uint8)
        pts=np.rint((np.array(points)+.5)/3-.5+[x,y]).astype(np.int32)
        cv2.fillPoly(gt,[pts],1)
        mask=np.zeros_like(gt)
        for r in packet['frames'][t]['masks']:
            if r[0]==int(selected):
                left,top,cut=unpack(r)
                mask[top:top+len(cut),left:left+cut.shape[1]]=cut
        yield dict(frame=t,source=t+110,id=selected,perspective=prior[t+110],
                   automatic=float((gt&mask).sum()/(gt|mask).sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description='复核漏车的候选、空标注帧和课堂轮廓')
    p.add_argument('--results',type=Path,default=DATA)
    p.add_argument('--matches',type=Path,default=DATA/'matches')
    p.add_argument('--truth',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'runs/analysis')
    a=p.parse_args()
    data={key:load(a.matches/(key+'.json.gz')) for key in ('flow','sensitive')}
    for name,rows in [('misses',candidates(a.truth,a.results,data)),
                      ('empty',empty(data)),('outline',compare(a.results))]:
        out=list(rows)
        save_csv(a.output/(name+'.csv'),out)
        print(name,len(out))
