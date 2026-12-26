"""[INPUT] 未叠加标注的视频帧、本地 YOLO26n 检测权重。
[OUTPUT] 每帧独立的候选车辆框。文件不含真实身份和人工标签。
[POS] 可选检测辅助实验。以固定顺序写入，跟踪器每次仅能读取当前帧。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import os
os.environ['YOLO_OFFLINE']='true'
os.environ['YOLO_AUTOINSTALL']='false'
import argparse
import gzip
import hashlib
import json
import time
from pathlib import Path
from traffic_data import DEV, HELD, ALL, open_data, files, decode
import cv2
import torch
from ultralytics import YOLO


def main(args):
    assert args.weights.is_file()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model = YOLO(str(args.weights))
    sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    keys = args.keys or {'dev':DEV,'held':HELD,'all':ALL}[args.split]
    args.output.mkdir(exist_ok=True,parents=True)
    for key in keys:
        dst = args.output/(key+'.json.gz')
        if args.resume and dst.exists():
            continue
        begin = time.monotonic()
        digest = hashlib.sha256()
        found = []
        with open_data(args.data,key) as source:
            _,paths = files(source,key)
            for begin_id in range(0,len(paths),4):
                frames = []
                for path in paths[begin_id:begin_id+4]:
                    blob = source.read(path)
                    digest.update(hashlib.sha256(blob).digest())
                    frames.append(decode(blob,cv2.IMREAD_COLOR))
                for result in model.predict(frames,imgsz=960,conf=.07,classes=[2,5,7],
                                            device=args.device,verbose=False,rect=True):
                    rows = result.boxes.data.cpu().tolist()
                    found.append([[*map(lambda x:round(x,2),row[:4]),round(row[4],5),int(row[5])]
                                  for row in rows])
        assert len(paths) == len(found)
        record = dict(seq=key,model='yolo26n.pt',weights_sha256=sha,
                      images_sha256=digest.hexdigest(),boxes=found)
        part = dst.with_suffix('.tmp')
        part.write_bytes(gzip.compress(json.dumps(record,separators=(',',':')).encode(),mtime=0))
        part.replace(dst)
        print(key,len(found),sum(map(len,found)),round(time.monotonic()-begin,1),'s',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--split',choices=['dev','held','all'],default='dev')
    parser.add_argument('--keys',nargs='+',choices=ALL)
    parser.add_argument('--resume',action='store_true')
    with torch.inference_mode():
        main(parser.parse_args())
