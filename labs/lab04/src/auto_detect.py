"""[INPUT] 本地检测权重与未经标注的连续彩色图像。
[OUTPUT] 每帧独立的车辆候选、模型及输入的摘要。
[POS] 全自动流程的第一步。只读取图像，不读取标注，不选择车辆。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import gzip
import hashlib
import json
import os
import time
from pathlib import Path
import cv2
from traffic_data import DEV, HELD, open_data, decode

EXTRA = ('K01','K05','K09','K11','K15','K17','K19','K20')
PARTS = dict(dev=DEV, held=HELD, extra=EXTRA, all=DEV+HELD+EXTRA)
MOTOR = (2,5,7)
ROAD = (1,2,3,5,7)


def images(z, seq):
    if seq.startswith('U'):
        lead = f'detrac_{int(seq[1:])}_MVI_'
        items = sorted(p for p in z.namelist() if p.startswith(lead) and '/image' in p and p.endswith('.jpg'))[:200]
        assert len(items)==200 and all(p.endswith(f'/image{i:06d}.jpg') for i,p in enumerate(items,1))
        return items
    lead = f'training/image_02/{int(seq[1:]):04d}/'
    items = sorted(p for p in z.namelist() if p.startswith(lead) and p.endswith('.png'))
    assert items and items==[lead+f'{i:06d}.png' for i in range(len(items))]
    return items


def dump(record, dest):
    blob = json.dumps(record,separators=(',',':'),allow_nan=False).encode()
    tmp = dest.with_suffix('.part')
    tmp.write_bytes(gzip.compress(blob,mtime=0,compresslevel=5))
    tmp.replace(dest)


def load(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


class Detector:
    def __init__(self, weights, device, size=1280, half=False, flip=False, categories=MOTOR, threshold=.035):
        os.environ['YOLO_OFFLINE']='true'
        os.environ['YOLO_AUTOINSTALL']='false'
        if not Path(weights).is_file():
            raise FileNotFoundError(weights)
        import torch
        from ultralytics import YOLO
        import ultralytics
        if half and device=='cpu':
            raise ValueError('CPU 请使用默认的单精度。')
        torch.set_num_threads(4)
        self.settings=dict(model=Path(weights).name,weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest(),
                           size=size,half=half,flip=flip,classes=list(categories),threshold=threshold,
                           ultralytics=ultralytics.__version__)
        self.yolo=YOLO(str(weights),task='detect')
        self.device=device

    def __call__(self,frames):
        s=self.settings
        inputs=[cv2.flip(im,1) for im in frames] if s['flip'] else frames
        outs=self.yolo.predict(inputs,imgsz=s['size'],conf=s['threshold'],classes=s['classes'],
                               device=self.device,verbose=False,rect=True,quantize=16 if s['half'] else 32)
        result=[]
        assert len(frames)==len(outs)
        for image,item in zip(frames,outs):
            h,w=image.shape[:2]
            detections=[]
            for x,y,u,v,c,k in item.boxes.data.cpu().tolist():
                if s['flip']:
                    x,u=w-u,w-x
                x,y,u,v=[round(t,2) for t in (x,y,u,v)]
                if u>x and v>y:
                    detections.append([x,y,u,v,round(c,5),int(k)])
            result.append(detections)
        return result


def process(detector, base, seq, batch):
    digest=hashlib.sha256()
    found=[]
    size=None
    with open_data(base,seq) as z:
        names=images(z,seq)
        for j in range(0,len(names),batch):
            ims=[]
            for name in names[j:j+batch]:
                b=z.read(name)
                digest.update(hashlib.sha256(b).digest())
                im=decode(b,cv2.IMREAD_COLOR)
                h,w=im.shape[:2]
                assert size is None or size==[w,h]
                size=[w,h]
                ims.append(im)
            found.extend(detector(ims))
    assert len(found)==len(names)
    return dict(seq=seq,**detector.settings,image_size=size,batch=batch,images_sha256=digest.hexdigest(),boxes=found)


def main():
    ap=argparse.ArgumentParser(description="从逐帧图像生成车辆候选")
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--weights',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--split',choices=PARTS,default='dev')
    ap.add_argument('--keys',nargs='+',choices=PARTS['all'])
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--threshold',type=float,default=.035)
    ap.add_argument('--size',type=int,default=1280)
    ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--half',action='store_true')
    ap.add_argument('--flip',action='store_true')
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    m=Detector(args.weights,args.device,args.size,args.half,args.flip,threshold=args.threshold)
    args.output.mkdir(exist_ok=True,parents=True)
    for seq in args.keys or PARTS[args.split]:
        path=args.output/(seq+'.json.gz')
        if args.resume and path.exists():
            old=load(path)
            assert old['seq']==seq and all(old[k]==v for k,v in m.settings.items()) and old['batch']==args.batch
            continue
        start=time.perf_counter()
        row=process(m,args.data,seq,args.batch)
        dump(row,path)
        print(seq,len(row['boxes']),sum(map(len,row['boxes'])),round(time.perf_counter()-start,2),'s',flush=True)


if __name__=='__main__':
    main()
