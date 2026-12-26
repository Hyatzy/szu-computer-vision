"""[INPUT] 一段普通视频和预训练权重。只选择功能，不需要目标、框、数量或起点。
[OUTPUT] 带编号的演示视频、轨迹与过线 CSV、逐像素记录和来源摘要。
[POS] 最终应用。空状态逐帧发现并关联，MobileSAM 只接收自动框。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from auto_detect import Detector,MOTOR,ROAD,dump
from auto_motion import gray,points
from auto_track import Tracker,Greedy
from auto_predict import FIXED,OPEN
from auto_fuse import fuse
from auto_memory import Parked
from auto_segment import Segmenter,pack,WEIGHT
from traffic_data import ROOT,save_csv

CATEGORIES={1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck'}
COLS='frame time_s id class_id name x1 y1 x2 y2 confidence center_x center_y area side'.split()
EVENTS='frame time_s id direction center_x center_y'.split()


def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


class Vehicles:
    def __init__(self,method,device,classes,boxes,remember=False):
        self.memory=Parked() if remember else None
        self.n=self.m=None
        if method in ('nano','flow'):
            self.n=Detector(ROOT/'detector/yolo26n.pt',device,960,categories=classes,threshold=.07)
        if method in ('sensitive','flow'):
            self.m=Detector(ROOT/'detector/yolo26m.pt',device,1280,device!='cpu',categories=classes)
        self.sam=None if boxes else Segmenter(device)
        self.tracker=Greedy() if method=='nano' else Tracker(OPEN if method=='sensitive' else FIXED)
        self.old=None

    def step(self,bgr):
        first=self.m([bgr])[0] if self.m else []
        second=self.n([bgr])[0] if self.n else []
        if self.m:
            boxes=fuse(first,second) if self.n else first
            current=gray(bgr)
            rows=self.tracker.step(boxes,points(self.old,current))
            self.old=current
        else:
            rows=self.tracker.step(second)
        masks=self.sam.predict(bgr,rows,tiles=True,rules=('single',))['single'] if self.sam and rows else []
        return (self.memory.step(rows) if self.memory else rows),masks


def centroid(mask):
    x,y,m=mask
    stats=cv2.moments(m,binaryImage=True) if m.size else {}
    if not stats.get('m00'):
        return None,None,0
    return x+stats['m10']/stats['m00'],y+stats['m01']/stats['m00'],int(stats['m00'])


class Crossing:
    def __init__(self,line):
        self.line=line
        self.previous={}
        self.seen=set()
        self.alarms=[]

    def update(self,t,fps,idx,cx,cy):
        if cy is None:
            return 'empty'
        off=cy-self.line
        if idx not in self.previous:
            if off!=0:
                self.previous[idx]=off
        elif idx not in self.seen and self.previous[idx]*off<=0:
            self.seen.add(idx)
            self.alarms.append(dict(frame=t,time_s=round(t/fps,5),id=idx,
                              direction='down' if self.previous[idx]<0 else 'up',
                              center_x=round(cx,4),center_y=round(cy,4)))
        return 'above' if off<0 else ('below' if off>0 else 'line')


def process(args):
    import torch
    cv2.setNumThreads(1)
    video=args.source
    if not video.is_file():
        raise FileNotFoundError(video)
    if args.limit is not None and args.limit<1:
        raise ValueError('帧数上限必须大于零')
    if not args.no_video and (args.output/'annotated.mp4').resolve()==video.resolve():
        raise ValueError('请更换输出目录，以免覆盖输入视频')
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError('无法打开本地视频')
    device=args.device
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    w,h=int(cap.get(3)),int(cap.get(4))
    if not (0<fps<1000 and w>0 and h>0):
        raise ValueError('视频尺寸或帧率无效')
    line=args.line if args.line is not None else h//2
    if not 0<=line<h:
        raise ValueError('参考线超出画面')
    state=Crossing(line)
    engine=Vehicles(args.method,device,MOTOR if args.cars_only else ROAD,args.boxes_only,args.remember)
    records=[]
    output=args.output
    output.mkdir(exist_ok=True,parents=True)
    total=0
    count=Counter()
    empty=0
    begin=time.perf_counter()
    with torch.inference_mode():
        while args.limit is None or total<args.limit:
            ok,bgr=cap.read()
            if not ok:
                break
            assert bgr.shape[:2]==(h,w)
            rows,masks=engine.step(bgr)
            first_events=len(state.alarms)
            items=[]
            for i,r in enumerate(rows):
                idx,x,y,u,v,score,c,_=r
                if args.boxes_only:
                    cx,cy,area=(x+u)/2,(y+v)/2,None
                else:
                    cx,cy,area=centroid(masks[i])
                    empty+=int(not area)
                side=state.update(total,fps,idx,cx,cy)
                loc=[None,None] if cx is None else [round(cx,4),round(cy,4)]
                items.append(dict(zip(COLS,[total,round(total/fps,5),idx,c,CATEGORIES[c],
                                            x,y,u,v,score,*loc,area,side])))
                count[idx]+=1
            records.append(dict(rows=items,masks=[pack(r[0],m) for r,m in zip(rows,masks)],
                                alarms=state.alarms[first_events:]))
            total+=1
            if total%50==0:
                print(total,'帧',len(items),'个当前编号',len(state.alarms),'次首次越线',flush=True)
    cap.release()
    if not total:
        raise ValueError('视频没有可解码帧')
    elapsed=time.perf_counter()-begin
    info=dict(source=video.name,input_sha256=hash_file(video),width=w,height=h,fps=fps,line=line,
              frames=total,method=args.method,device=device,uses_masks=not args.boxes_only,
              detections=[m.settings for m in (engine.m,engine.n) if m],
              mobile_sam_sha256=hash_file(WEIGHT) if engine.sam else None,
              identities=len(count),ids_min5=sum(n>=5 for n in count.values()),
              observations=sum(count.values()),empty_masks=empty,alarms=len(state.alarms),
              initial=len(records[0]['rows']),max_visible=max(len(f['rows']) for f in records),
              encodings=engine.sam.encodings if engine.sam else 0,
              inference_seconds=round(elapsed,4))
    if args.remember:
        info['remember']=True
    save_csv(output/'observations.csv',[r for f in records for r in f['rows']],COLS)
    save_csv(output/'crossings.csv',state.alarms,EVENTS)
    dump(dict(info=info,frames=records),output/'video.json.gz')
    (output/'metadata.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    print(f"共 {total} 帧，初帧 {info['initial']} 个编号，累计 {len(count)} 个编号，首次越线 {len(state.alarms)} 次。")
    if not args.no_video:
        from auto_render import render
        render(video,output/'video.json.gz',output/'annotated.mp4')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='从空状态自动标出并跟踪车辆；只接受本地文件。')
    ap.add_argument('--source',type=Path,default=ROOT/'data/traffic_clip.mp4')
    ap.add_argument('--output',type=Path,default=ROOT/'runs/automatic')
    ap.add_argument('--method',choices=['flow','sensitive','nano'],default='flow')
    ap.add_argument('--device',default='auto')
    ap.add_argument('--line',type=int,help='水平线的纵坐标。省略时在画面中间')
    ap.add_argument('--cars-only',action='store_true',help='仅汽车、客车、卡车。默认还检测自行车和摩托车')
    ap.add_argument('--boxes-only',action='store_true',help='只用框中心，跳过分割')
    ap.add_argument('--no-video',action='store_true',help='只保存可复核的轨迹与逐帧结果')
    ap.add_argument('--remember',action='store_true',help='在遮挡后尝试接回画面内停留车辆的旧编号')
    ap.add_argument('--limit',type=int,help='只运行开头指定帧数')
    process(ap.parse_args())
