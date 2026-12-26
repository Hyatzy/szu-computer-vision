"""[INPUT] UA-DETRAC 框与忽略区、KITTI-MOTS 实例图、车载遮挡级别。
[OUTPUT] 独立评分专用的逐帧参考缓存。只在本地生成。
[POS] 标签只进入评分端。选车不设尺寸、时长、位置和起点限制。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from auto_detect import PARTS, images, dump
from traffic_data import open_data, decode, mask_boxes


def boxes_csv(z,names):
    source=names[0].split('/')[0]
    raw=z.read(source+'/annotations.csv')
    truth=[[] for _ in names]
    areas=[[] for _ in names]
    for r in csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))):
        t=int(r['filename'][5:-4])-1
        if not 0<=t<len(names):
            continue
        assert names[t].endswith('/'+r['filename'])
        coords=[float(r[k]) for k in ('xmin','ymin','xmax','ymax')]
        if r['class']=='ignored':
            areas[t].append(coords)
        else:
            ident=int(r['target_id'])
            assert r['class']=='vehicle' and ident>=0
            truth[t].append([ident,*coords,-1])
    assert all(a==areas[0] for a in areas)
    return source,truth,areas[0],hashlib.sha256(raw).hexdigest()


def masks(base,seq,count):
    number=f'{int(seq[1:]):04d}'
    with ZipFile(base/'data_tracking_label_2.zip') as labels:
        tracking=labels.read('training/label_02/'+number+'.txt')
    occlusion={}
    for line in tracking.decode().splitlines():
        cols=line.split()
        if cols[2]=='Car':
            occlusion[int(cols[0]),1000+int(cols[1])]=int(cols[4])
    truth,areas=[],[]
    digest=hashlib.sha256(tracking)
    with ZipFile(base/'instances.zip') as inst:
        for i in range(count):
            raw=inst.read(f'instances/{number}/{i:06}.png')
            digest.update(hashlib.sha256(raw).digest())
            labels=decode(raw,-1)
            assert labels.dtype==np.uint16
            truth.append([[idx,*box,occlusion.get((i,idx),-1)] for idx,box in mask_boxes(labels).items()])
            regions=np.packbits(labels==10000).tobytes()
            areas.append(base64.b64encode(regions).decode())
    return number,truth,areas,digest.hexdigest()


def read_reference(base,seq):
    ua=seq.startswith('U')
    with open_data(base,seq) as z:
        names=images(z,seq)
        h,w=decode(z.read(names[0]),1).shape[:2]
        digest=hashlib.sha256()
        for name in names:
            digest.update(hashlib.sha256(z.read(name)).digest())
        source,truth,areas,sha=boxes_csv(z,names) if ua else masks(base,seq,len(names))
    for rows in truth:
        assert len(set(r[0] for r in rows))==len(rows)
        assert all(x<u and y<v for _,x,y,u,v,_ in rows)
    return dict(seq=seq,source=source,labels=truth,ignore=areas,image_size=[w,h],
                images_sha256=digest.hexdigest(),reference_sha256=sha)


def main():
    p=argparse.ArgumentParser(description='建立本地评分缓存')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',default='dev',choices=PARTS)
    p.add_argument('--keys',nargs='+',choices=PARTS['all'])
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    cv2.setNumThreads(1)
    a.output.mkdir(exist_ok=True,parents=True)
    for seq in a.keys or PARTS[a.split]:
        dest=a.output/(seq+'.json.gz')
        if a.resume and dest.exists():
            continue
        record=read_reference(a.data,seq)
        dump(record,dest)
        print(seq,len(record['labels']),len({r[0] for b in record['labels'] for r in b}),
              sum(map(len,record['labels'])),flush=True)


if __name__=='__main__':
    main()
