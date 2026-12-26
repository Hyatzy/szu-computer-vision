"""[INPUT] UA-DETRAC 格式化训练包或 KITTI 左相机包及 KITTI-MOTS 官方 PNG 实例图。
[OUTPUT] 逐帧可见框、序列入口、只含首框的任务表和输入摘要。
[POS] 评测器专用。跟踪器只能收到首框和顺序读取的图像。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
from dataclasses import dataclass
import csv, io, hashlib, json
import cv2
import numpy as np

UDEV=tuple('U%02d'%i for i in range(1,14))
UTEST=tuple('U%02d'%i for i in range(14,61))
KDEV=('K00','K03','K04','K12')
KTEST=('K02','K06','K07','K08','K10','K13','K14','K16','K18')
DEV=UDEV+KDEV
HELD=UTEST+KTEST
ALL=DEV+HELD
ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'outputs/real'

def table(file):
    with Path(file).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save_csv(file,rows,cols=None):
    file=Path(file)
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols or list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def open_data(base,key):
    # 完整 ZIP 与本机逐片段的无损子集共用相同文件名与原始图像编码。
    split=Path(base)/'selected'/(key+'.zip')
    if split.is_file():return ZipFile(split)
    return ZipFile(Path(base)/('ua_detrac_training_set.zip' if key.startswith('U') else 'data_tracking_image_2.zip'))

def files(z,key):
    if key.startswith('U'):
        prefix,=[s for s in z.namelist() if s.startswith('detrac_%d_MVI_'%int(key[1:])) and s.endswith('/annotations.csv')]
        folder=prefix.rsplit('/',1)[0]
        if (folder.split('_')[-1][:2]=='20')!=(key in UDEV):raise ValueError('UA 编号与分组不一致')
        return folder,[f'{folder}/image{i:06d}.jpg' for i in range(1,201)]
    stem='%04d'%int(key[1:])
    return stem,sorted(n for n in z.namelist() if n.startswith('training/image_02/'+stem+'/')and n.endswith('.png'))

def decode(blob,flag):
    image=cv2.imdecode(np.frombuffer(blob,np.uint8),flag)
    if image is None:raise ValueError('图像解码失败')
    return image

def mask_boxes(labels):
    ids=np.flatnonzero(np.bincount(labels.reshape(-1),minlength=2000)[1000:2000])+1000
    out={}
    for vehicle in ids:
        x,y,w,h=cv2.boundingRect(cv2.compare(labels,int(vehicle),cv2.CMP_EQ))
        out[int(vehicle)]=(x,y,x+w,y+h)
    return out

def eligible(box,width,height):
    x,y,u,v=box
    return min(x,y,width-u,height-v)>=2 and min(u-x,v-y)>=24

@dataclass(frozen=True)
class Task:
    target:int
    start:int
    stop:int
    prompt:tuple

class Sequence:
    def __init__(self,base,key):
        if key not in ALL:raise ValueError(key)
        self.key=key
        self.ua=key.startswith('U')
        self.frames=[]
        self.boxes=[]
        self.labels=[]
        self.offset=1 if self.ua else 0
        self.tracks=defaultdict(list)
        digest=hashlib.sha256()
        with open_data(base,key)as z:
            self.name,paths=files(z,key)
            assert paths
            for i,path in enumerate(paths):
                assert path.endswith(f'{i+self.offset:06d}.'+('jpg' if self.ua else 'png'))
                blob=z.read(path)
                digest.update(hashlib.sha256(blob).digest())
                self.frames.append(blob)
            self.image_digest=digest.hexdigest()
            self.h,self.w=decode(self.frames[0],1).shape[:2]
            if self.ua:
                self.boxes=[{} for _ in paths]
                text=z.read(self.name+'/annotations.csv')
                digest.update(hashlib.sha256(text).digest())
                for row in csv.DictReader(io.StringIO(text.decode('utf-8-sig'))):
                    t=int(row['filename'][5:-4])-1
                    if not (0<=t<len(paths)) or row['class']!='vehicle':continue
                    ident=int(row['target_id'])
                    if ident<0:continue
                    box=tuple(float(row[c])for c in ('xmin','ymin','xmax','ymax'))
                    assert (int(row['height']),int(row['width']))==(self.h,self.w)
                    assert ident not in self.boxes[t] and box[2]>box[0] and box[3]>box[1],(key,t,ident)
                    self.boxes[t][ident]=box
            else:
                with ZipFile(Path(base)/'instances.zip')as labels:
                    for i in range(len(paths)):
                        b=labels.read(f'instances/{self.name}/{i:06d}.png')
                        digest.update(hashlib.sha256(b).digest())
                        a=decode(b,-1)
                        assert a.dtype==np.uint16 and a.shape==(self.h,self.w)
                        self.boxes.append(mask_boxes(a))
                        self.labels.append(b)
        for t,rows in enumerate(self.boxes):
            for ident in rows:self.tracks[ident].append(t)
        self.digest=digest.hexdigest()

    def jobs(self):
        self.rejected=0
        self.single=0
        out=[]
        for ident,ids in self.tracks.items():
            start=next((t for t in ids if eligible(self.boxes[t][ident],self.w,self.h)),None)
            if start is None:
                self.rejected+=1
                continue
            stop=max(t for t in ids if t<start+(200 if self.ua else 100))
            if stop==start:
                self.single+=1
                continue
            out.append(Task(ident,start,stop,self.boxes[start][ident]))
        return sorted(out,key=lambda task:(task.start,task.target))
