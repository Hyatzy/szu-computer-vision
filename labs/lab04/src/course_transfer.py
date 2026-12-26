"""[INPUT] 原课堂片段、模拟遮挡规则、八帧近似轮廓及同帧独立检测候选。
[OUTPUT] 原方法和外测方案在同一课堂片段上逐帧运行的定位、分割、首次越线表。
[POS] 在外测规则冻结后回测。全程从同一个课堂首框开始。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import os
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_AUTOINSTALL']='false'
import argparse
import json
import gzip
import hashlib
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
import torch
import adaptive
import robust
import run_experiment as m
from traffic_data import save_csv
from traffic_eval import run_one
from traffic_camera import camera_motion

DEST = m.OUT_DIR/'real'/'course'
EXTRA = dict(center=(193,212,374,333,451,456),exit=(220,237,313,412,398,579))


def stress_cases():
    # 四个窗口、三种挡板。位置、图案与持续时间不根据运行结果调整。
    points = ((177,435,370),(190,414,395),(203,393,430),(216,373,490))
    forms = ((10,42),(18,66),(26,90))
    out = {}
    for i,(start,x,y) in enumerate(points,1):
        for j,(duration,width) in enumerate(forms,1):
            out[f'window{i}_panel{j}'] = start,x,y,duration,width,j
    return out


def stress_clip(data,setting):
    begin,x,y,duration,width,form = setting
    out = []
    for k,original in data:
        frame = original
        age = 110+k-begin
        if 0<=age<duration:
            frame = original.copy()
            dx = round(1.35*(age-duration/2)) if form==3 else 0
            a = x-width//2+dx
            region = frame[y-71:y+71,a:a+width]
            if form==1:
                region[:] = 96
            elif form==2:
                i,j = np.indices(region.shape[:2])
                region[:] = (50+128*((i//8+j//14)%2))[:,:,None]
            else:
                region[:] = data[0][1][330:472,80:80+width]
        out.append((k,frame))
    return out


def proposals(out,weights,data,cases,make):
    from ultralytics import YOLO
    if not weights.is_file():
        raise FileNotFoundError(weights)
    model = YOLO(str(weights))
    output = {}
    for case in cases:
        frames = make(data,case)
        unseen = []
        for _,image in frames:
            key = hashlib.sha256(image).hexdigest()
            if key not in output:
                unseen.append((key,image))
        for start in range(0,len(unseen),4):
            batch = unseen[start:start+4]
            results = model.predict([im for key,im in batch],imgsz=960,conf=.07,
                                    classes=[2,5,7],device='cpu',verbose=False,rect=True)
            for (key,_),result in zip(batch,results):
                output[key] = [[*map(lambda x:round(x,2),row[:4]),round(row[4],5),int(row[5])]
                               for row in result.boxes.data.cpu().tolist()]
    record = dict(weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),boxes=output)
    out.write_bytes(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))


class Movie:
    def __init__(self,model,detections):
        self.model = model
        self.detections = detections
        self.cache = OrderedDict()

    def feed(self,frames):
        self.calls = 0
        self.frames = frames
        for self.k,bgr in frames:
            self.key = hashlib.sha256(bgr).hexdigest()
            yield self.k,bgr

    def candidates(self):
        return np.asarray(self.detections[self.key],float).reshape(-1,6)

    def camera(self):
        frames = self.frames[self.k-1:self.k+1]
        return camera_motion(*(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for _,im in frames))

    def set_image(self,rgb):
        p = self.model
        features = self.cache.pop(self.key,None)
        if features is None:
            p.set_image(rgb)
            features = (p.features,p.original_size,p.input_size)
        else:
            p.features,p.original_size,p.input_size = features
            p.is_image_set = True
        self.cache[self.key] = features
        if len(self.cache)>128:
            self.cache.popitem(last=False)

    def predict(self,**kwargs):
        self.calls += 1
        return self.model.predict(**kwargs)


def run(args):
    robust.TESTS.update(EXTRA)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    data = m.load_sampled_frames(m.VIDEO_PATH,1)[0]
    folder = args.output
    folder.mkdir(parents=True,exist_ok=True)
    pro = folder/'candidates.json.gz'
    cases = stress_cases() if args.stress else robust.TESTS
    make = (lambda frames,case:stress_clip(frames,cases[case])) if args.stress else robust.occlude
    methods = ('perspective','identity') if args.stress else ('perspective','no_detector','identity')
    if args.weights:
        proposals(pro,args.weights,data,cases,make)
    boxes = json.loads(gzip.decompress(pro.read_bytes()))['boxes']
    stream = Movie(m.build_predictor('cpu'),boxes)
    summary,lines,scores = [],[],[]
    for case in cases:
        frames = make(data,case)
        for method in methods:
            images = {k:[] for k in adaptive.OUTLINES}
            selected = {k:np.zeros(frames[0][1].shape[:2],bool) for k in adaptive.OUTLINES}
            timeline = []

            def receive(k,mask,action):
                center,box,size = robust.area(mask)
                if k in selected:
                    selected[k] = mask.astype(bool)
                timeline.append(dict(test=case,method=method,source=110+k,action=action,
                                     cx=center[0],cy=center[1],area=int(size)))

            run_one(stream,method,stream.feed(frames),m.INIT_BOX,receive)
            first = next((r['source'] for r in timeline if r['cy']>=400),None)
            count = len(timeline)
            for k in range(count,len(frames)):
                timeline.append(dict(test=case,method=method,source=110+k,action='lost',
                                     cx=None,cy=None,area=0))
            lines.extend(timeline)
            part = adaptive.measure(frames,case,method,selected,images)
            scores.extend(part)
            summary.append(dict(test=case,method=method,emitted=count,calls=stream.calls,first=first,
                                iou=np.mean([x['iou'] for x in part]),last_iou=part[-1]['iou']))
            print(case,method,count,stream.calls,first,round(summary[-1]['iou'],4),flush=True)
    for name,items in [('summary',summary),('positions',lines),('iou',scores)]:
        save_csv(folder/(name+'.csv'),items)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    parser.add_argument('--stress',action='store_true')
    parser.add_argument('--weights',type=Path,help='重新计算候选时提供本地 yolo26n.pt')
    with torch.inference_mode():
        args = parser.parse_args()
        args.output = args.output or (DEST/'stress' if args.stress else DEST)
        run(args)
        from course_gate import select
        select(args.output,args.output)
