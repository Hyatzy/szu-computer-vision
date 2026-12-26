"""[INPUT] KITTI-MOTS 原始实例 PNG、打包的局部二值预测和逐帧计分表。
[OUTPUT] 独立复算的逐视频像素审计。发现坐标、面积或关联错误即停止。
[POS] 不调用轨迹生成器和原计分函数。用直方图核算本车及所有其他车的重合度。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import gzip
import itertools
import tempfile
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from traffic_metrics import BASE, read, save


def unpack(z,vehicle,frame,box):
    x,y,u,v = box
    n = (u-x)*(v-y)
    if not n:
        assert box==(0,0,0,0) and f'{vehicle}/{frame}' not in z.NameToInfo
        return np.zeros((0,0),bool)
    raw = z.read(f'{vehicle}/{frame}')
    assert len(raw)==(n+7)//8
    mask = np.unpackbits(np.frombuffer(raw,dtype=np.uint8),count=n).reshape(v-y,u-x).astype(bool)
    assert mask[0].any() and mask[-1].any() and mask[:,0].any() and mask[:,-1].any()
    return mask


def audit(path,instances,key,rows):
    @lru_cache(maxsize=104)
    def label(frame):
        raw = instances.read(f'instances/00{key[1:]}/{frame:06d}.png')
        a = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
        assert a.dtype==np.uint16
        hist = np.bincount(a.ravel(),minlength=2000)[1000:2000]
        return a,hist

    predictions = missed = pixels = seeds = 0
    with ZipFile(path) as z:
        assert len(z.namelist())==len(set(z.namelist()))
        for r in rows:
            who,t = int(r['vehicle']),int(r['frame'])
            box = tuple(int(r['p'+k]) for k in 'xyuv')
            patch = unpack(z,who,t,box)
            a,hist = label(t)
            x,y,u,v = box
            assert 0<=x<=u<=a.shape[1] and 0<=y<=v<=a.shape[0]
            idx = who-1000
            assert hist[idx]>0
            pred = a[y:v,x:u][patch]
            inside = np.bincount(pred,minlength=2000)[1000:2000]
            union = hist+len(pred)-inside
            ratios = inside/np.maximum(union,1)
            assert int(r['intersection'])==inside[idx] and int(r['union'])==union[idx]
            assert abs(float(r['iou'])-ratios[idx])<1e-9
            ratios[idx] = 0.
            assert abs(float(r['rival_iou'])-ratios.max())<1e-9
            if ratios.max()>0:
                assert int(r['rival'])>=1000 and ratios[int(r['rival'])-1000]==ratios.max()
            else:
                assert int(r['rival'])==-1
            seeds += int(r['seed'])
            predictions += int(len(pred)>0)
            missed += int(len(pred)==0)
            pixels += len(pred)
        assert predictions==len(z.namelist())
    label.cache_clear()
    return dict(seeds=seeds,scored=predictions+missed-seeds,stored=predictions,empty=missed,
                foreground_pixels=int(pixels))


def run(args):
    meta = read(args.output/'manifest.csv')
    results = []
    with ZipFile(args.instances) as annotations:
        for method in dict.fromkeys(x['method'] for x in meta):
            with gzip.open(args.output/'frames'/(method+'.csv.gz'),'rt') as f:
                for key,part in itertools.groupby(csv.DictReader(f),lambda r:r['seq']):
                    if key.startswith('U'):
                        continue
                    stats = audit(args.masks/method/(key+'.zip'),annotations,key,part)
                    record, = [r for r in meta if r['seq']==key and r['method']==method]
                    assert stats['seeds']==int(record['eligible']) and stats['scored']==int(record['scored'])
                    results.append(dict(seq=key,method=method,**stats))
    dest = args.output/'mask_check.csv'
    if args.write:
        save(dest,results)
    else:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/dest.name
            save(path,results)
            assert path.read_bytes()==dest.read_bytes()
    print(sum(r['seeds']+r['scored'] for r in results),'条掩膜记录与原始像素标注完全一致。')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,default=BASE)
    cli.add_argument('--instances',type=Path,required=True)
    cli.add_argument('--masks',type=Path)
    cli.add_argument('--write',action='store_true')
    args = cli.parse_args()
    args.masks = args.masks or args.output/'kitti_masks'
    run(args)
