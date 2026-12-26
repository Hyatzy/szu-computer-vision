"""[INPUT] 真实视频、车辆首框、MobileSAM 模型及独立评价用的逐帧标注。
[OUTPUT] 每个方法、每段视频的提示记录、逐帧得分和校验信息。可另存预测轮廓。
[POS] 单向提供图像。参照标注只在选取起点和计分时使用。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import cv2
import numpy as np
import torch
from traffic_data import ALL, DEV, HELD, Sequence, decode
import run_experiment as m
import robust

FIELDS='seq vehicle frame seed gx gy gu gv px py pu pv intersection union iou rival rival_iou overlap action'.split()


class Stream:
    """复用同一张图像的编码。不同车辆间不共享位置、运动、分割或提示。"""
    def __init__(self, sequence, model, memo=None, proposals=None):
        self.model = model
        self.index = None
        self._images = sequence.frames
        self.embeddings = OrderedDict()
        self.memo = memo
        self.proposals = None
        if proposals:
            path = proposals/(sequence.key+'.json.gz')
            found = json.loads(gzip.decompress(path.read_bytes()))
            assert found['images_sha256'] == sequence.image_digest
            assert found['seq'] == sequence.key and len(found['boxes']) == len(self._images)
            self.proposals = found['boxes']
        self.encodes = 0
        self.decodes = 0
        self.limit = 210 if sequence.ua else 125
        self.image = lru_cache(maxsize=self.limit)(
            lambda i: decode(self._images[i], cv2.IMREAD_COLOR))

    def frames(self, start, stop):
        for i in range(start, stop + 1):
            self.index = i
            yield i - start, self.image(i)

    @lru_cache(maxsize=256)
    def _camera(self,index):
        from traffic_camera import camera_motion
        a,b = [cv2.cvtColor(self.image(i),cv2.COLOR_BGR2GRAY) for i in (index-1,index)]
        return camera_motion(a,b)

    def camera(self):
        return self._camera(self.index)

    def candidates(self):
        if self.proposals is None:
            raise ValueError('此方法需要通过 --proposals 提供独立检测结果')
        return np.array(self.proposals[self.index],dtype=float).reshape(-1,6)

    def set_region(self,rgb):
        self.model.set_image(rgb)
        self.encodes += 1

    def set_image(self, rgb):
        # 仅复用当前时刻对应的特征，不复用任何车辆的解码结果。
        p = self.model
        i = self.index
        feature = self.embeddings.pop(i, None)
        disk = self.memo / f'{i}.npy' if self.memo else None
        if feature is None and disk and disk.exists():
            feature = torch.from_numpy(np.load(disk, allow_pickle=False)).to(p.device)
            assert feature.shape == (1, 256, 64, 64) and feature.dtype == torch.float32
        if feature is None:
            p.set_image(rgb)
            feature = p.features
            self.encodes += 1
            if disk:
                disk.parent.mkdir(exist_ok=True, parents=True)
                np.save(disk, feature.cpu().numpy())
        else:
            p.original_size = rgb.shape[:2]
            p.input_size = p.transform.get_preprocess_shape(
                *p.original_size, p.model.image_encoder.img_size)
            p.features = feature
            p.is_image_set = True
        self.embeddings[i] = feature
        if len(self.embeddings) > self.limit:
            self.embeddings.popitem(last=False)

    def predict(self, **kwargs):
        self.decodes += 1
        return self.model.predict(**kwargs)

    def clear(self):
        self._camera.cache_clear()
        self.image.cache_clear()
        self.embeddings.clear()
        self.model.reset_image()


def box_area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def common(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))


def compact(mask):
    if mask is None:
        return (0,0,0,0), None
    x,y,w,h = cv2.boundingRect(mask)
    return (x,y,x+w,y+h), mask[y:y+h,x:x+w] if w*h else None


def comparisons(source, label, i, target, box, crop):
    boxes = source.boxes[i]
    other, rival, overlap = -1, 0., 0.
    own = boxes[target]
    if not source.ua:
        labels = label(i)
        size = cv2.countNonZero(crop) if crop is not None else 0
    for ident, gt in boxes.items():
        if ident != target:
            overlap = max(overlap, common(own,gt) / box_area(own))
            if not common(gt,box):
                continue
        if source.ua:
            inter = common(gt,box)
            union = box_area(gt) + box_area(box) - inter
        else:
            x,y,u,v = gt
            ref = labels[y:v,x:u] == ident
            inter = 0
            if common(gt,box):
                x0,y0,x1,y1 = box
                inter = int(np.count_nonzero((labels[y0:y1,x0:x1] == ident) & crop))
            union = int(np.count_nonzero(ref)) + size - inter
        if ident == target:
            hit, total = inter, union
        elif inter > rival * union:
            other, rival = ident, inter/union
    return hit, total, other, rival, overlap


def number(x):
    if isinstance(x, (int,np.integer)):
        return int(x)
    return format(x,'.12g')


def run_one(stream, method, frames, initial, emit):
    cv2.setRNGSeed(20261226)
    if method == 'perspective':
        robust.track(stream, frames, 14, True, True, initial, emit)
    else:
        from traffic_tracker import track
        track(stream, frames, initial, emit, method)


def evaluate(source, stream, method, outdir, masks):
    key = source.key
    label = lru_cache(maxsize=120)(lambda i: decode(source.labels[i], -1))
    outdir = outdir / method
    outdir.mkdir(exist_ok=True,parents=True)
    dest = outdir / (key+'.csv.gz')
    meta = outdir / (key+'.json')
    if meta.exists():
        meta.unlink()
    if masks:
        folder = masks / method
        folder.mkdir(exist_ok=True,parents=True)
        z = ZipFile(folder / (key+'.zip'), 'w', compression=ZIP_DEFLATED, compresslevel=3)
    tasks = source.jobs()
    summary = []
    before = stream.decodes
    count = 0
    text = io.StringIO()
    rows = csv.writer(text,lineterminator='\n')
    rows.writerow(FIELDS)
    for job in tasks:
        t, start = job.target, job.start
        scores = []
        last = -1

        def emit(k, mask, action):
            nonlocal last, count
            assert k == last+1
            last = k
            i = start+k
            assert i <= job.stop
            if t not in source.boxes[i]:
                return
            box, crop = compact(mask)
            if masks and crop is not None:
                z.writestr(f'{t}/{i+source.offset}', np.packbits(crop).tobytes())
            inter, union, rival, rival_iou, overlap = comparisons(source,label,i,t,box,crop)
            iou = inter/union
            rows.writerow([key,t,i+source.offset,int(k==0),*map(number,source.boxes[i][t]),*box,
                           number(inter),number(union),number(iou),rival,number(rival_iou),
                           number(overlap),action])
            if k:
                scores.append(iou)
                count += 1

        run_one(stream,method,stream.frames(start,job.stop),job.prompt,emit)
        # 提前失去目标时，余下的每一个有标注时刻仍在分母中。
        for k in range(last+1,job.stop-start+1):
            emit(k,None,'lost')
        assert len(scores) == sum(start < i <= job.stop for i in source.tracks[t])
        summary.append(float(np.mean(scores)))
    if masks:
        z.close()
    dest.write_bytes(gzip.compress(text.getvalue().encode(),compresslevel=6,mtime=0))
    stat = dict(seq=key, source=source.name, split='dev' if key in DEV else 'held',
                frames=len(source.frames), targets=len(source.tracks), rejected=source.rejected,
                single=source.single, eligible=len(tasks), scored=count, input_sha256=source.digest,
                method=method, decoder_calls=stream.decodes-before,
                output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    meta.write_text(json.dumps(stat,indent=2)+'\n',encoding='utf-8')
    label.cache_clear()
    return len(tasks),count,round(float(np.mean(summary)),5) if summary else None,stat['decoder_calls']


def run(args):
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    model = m.build_predictor(args.device)
    keys = args.keys or {'dev':DEV, 'held':HELD, 'all':ALL}[args.split]
    for key in keys:
        methods = [name for name in args.methods if not (args.resume and
                   (args.output/name/(key+'.json')).is_file() and
                   (not args.masks or (args.masks/name/(key+'.zip')).is_file()))]
        if not methods:
            continue
        source = Sequence(args.data,key)
        memo = args.memo/(key+'-'+source.digest[:12]+'-'+args.device) if args.memo else None
        stream = Stream(source,model,memo,args.proposals)
        for method in methods:
            begin = time.monotonic()
            values = evaluate(source,stream,method,args.output,args.masks)
            print(key,method,*values,round(time.monotonic()-begin,2),'s',time.strftime('%H:%M:%S'),flush=True)
        stream.clear()
        del source, stream


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description='使用独立标注评价首框提示后的跟踪。')
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--methods',nargs='+',default=['perspective','flow','refresh','no_detector','identity'])
    cli.add_argument('--split',choices=['dev','held','all'],default='dev')
    cli.add_argument('--keys',choices=ALL,nargs='+')
    cli.add_argument('--proposals',type=Path)
    cli.add_argument('--memo',type=Path,help='可选。同一模型专属的图像编码缓存目录')
    cli.add_argument('--masks',type=Path,help='可选。保存打包后的局部二值掩膜')
    cli.add_argument('--resume',action='store_true')
    with torch.inference_mode():
        run(cli.parse_args())
