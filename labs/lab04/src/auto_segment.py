"""[INPUT] 检测与跟踪自动产生的框、原始图像和 MobileSAM 权重。
[OUTPUT] 各个预测编号的可见车身掩膜。没有人工框或类别标注输入。
[POS] 可处理整个画面或将局部车身拼成方阵。预测结果保留像素坐标。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import base64
import hashlib
import math
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from auto_detect import PARTS, images, load, dump
from traffic_data import ROOT,open_data,decode

WEIGHT=ROOT/'MobileSAM/weights/mobile_sam.pt'


def limits(r,shape,pad=0.):
    h,w=shape[:2]
    x,y,u,v=r[1:5]
    dx,dy=pad*(u-x),pad*(v-y)
    return max(0,round(x-dx)),max(0,round(y-dy)),min(w,round(u+dx)),min(h,round(v+dy))


def rect(r,shape):
    x,y,u,v=limits(r,shape)
    return x,y,np.ones((max(v-y,0),max(u-x,0)),np.uint8)


def pack(idx,item):
    x,y,m=item
    l,t,w,h=cv2.boundingRect(m) if m.size else (0,0,0,0)
    raw=np.packbits(m[t:t+h,l:l+w]).tobytes()
    return [idx,x+l,y+t,w,h,base64.b64encode(raw).decode('ascii')]


def unpack(r):
    idx,x,y,w,h,body=r
    a=np.frombuffer(base64.b64decode(body),np.uint8)
    assert len(a)==(w*h+7)//8
    return x,y,np.unpackbits(a,count=w*h).reshape(h,w)


def chip(image,group):
    """一次编码至多九辆车。按较长边等比例放大，各车四周保留背景。"""
    n=math.ceil(math.sqrt(len(group)))
    side=1024//n
    canvas=np.full((1024,1024,3),114,dtype=np.uint8)
    maps=[]
    for j,r in enumerate(group):
        x,y,u,v=r[1:5]
        span=max(16.,1.65*max(u-x,v-y))
        z=side/span
        a,b=(side-z*(x+u))*.5,(side-z*(y+v))*.5
        xx,yy=side*(j%n),side*(j//n)
        block=cv2.warpAffine(image,np.array([[z,0,a],[0,z,b]],np.float32),(side,side),
                             flags=cv2.INTER_LINEAR,borderValue=(114,114,114))
        canvas[yy:yy+side,xx:xx+side]=block
        maps.append((z,z,a+xx,b+yy))
    return canvas,maps


def select(logits,scores,box,rule):
    """用模型置信度和掩膜外接框的一致程度选候选，绝不接触参考轮廓。"""
    if rule=='single':
        return logits[0]
    if rule=='best':
        return logits[1+int(np.argmax(scores[1:]))]
    left,top,right,bottom=box
    values=[]
    for m,q in zip(logits,scores):
        binmask=(m>0).astype(np.uint8)
        x,y,w,h=cv2.boundingRect(binmask)
        inter=max(0,min(x+w,right)-max(x,left))*max(0,min(y+h,bottom)-max(y,top))
        area=max(1,(right-left)*(bottom-top))
        agreement=inter/max(w*h+area-inter,1)
        fill=min(1.,binmask.sum()/(.52*area))
        values.append(float(q)+.48*agreement+.20*fill)
    return logits[int(np.argmax(values))]


def resolve(items,rows,shape):
    """同一像素归入局部前景证据较强的编号。返回各框局部二值图。"""
    if not items:
        return []
    score=np.zeros(shape[:2],np.float32)
    owner=np.zeros(shape[:2],np.int32)
    for j,(x,y,l) in enumerate(items,1):
        if not l.size:
            continue
        h,w=l.shape
        target=score[y:y+h,x:x+w]
        proposal=l*(.75+.25*rows[j-1][5])
        update=proposal>target
        target[update]=proposal[update]
        owner[y:y+h,x:x+w][update]=j
    return [(x,y,(owner[y:y+len(m),x:x+m.shape[1]]==j).astype(np.uint8))
            for j,(x,y,m) in enumerate(items,1)]


class Segmenter:
    def __init__(self,device='cpu',weights=WEIGHT):
        import torch
        sys.path.insert(0,str(ROOT/'MobileSAM'))
        from mobile_sam import SamPredictor,sam_model_registry
        torch.set_num_threads(4)
        self.device=device
        self.torch=torch
        self.predictor=SamPredictor(sam_model_registry['vit_t'](checkpoint=str(weights)).eval().to(device))
        self.encodings=0
        self.boxes=0

    def raw(self,image,rows,tiles):
        """将 256 分辨率的 logit 图映回原图像素中心，只读取目标附近的区域。"""
        p=self.predictor
        torch=self.torch
        n=9 if tiles else max(1,len(rows))
        for first in range(0,len(rows),n):
            group=rows[first:first+n]
            if tiles:
                view,maps=chip(image,group)
            else:
                view=image
                h,w=image.shape[:2]
                vh,vw=p.transform.get_preprocess_shape(h,w,1024)
                maps=[(vw/w,vh/h,0.,0.)]*len(group)
            p.set_image(view,image_format='BGR')
            self.encodings+=1
            for start in range(0,len(group),10):
                small=group[start:start+10]
                transforms=maps[start:start+10]
                prompt=[]
                for r,(zx,zy,dx,dy) in zip(small,transforms):
                    x,y,u,v=r[1:5]
                    prompt.append([zx*x+dx,zy*y+dy,zx*u+dx,zy*v+dy])
                box=torch.as_tensor(prompt,device=self.device,dtype=torch.float32)
                sparse,dense=p.model.prompt_encoder(points=None,boxes=box,masks=None)
                logits,score=p.model.mask_decoder.predict_masks(
                    image_embeddings=p.features,image_pe=p.model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse,dense_prompt_embeddings=dense)
                self.boxes+=len(small)
                for r,tr,raw,scores in zip(small,transforms,logits.cpu().numpy(),score.cpu().numpy()):
                    zx,zy,dx,dy=tr
                    x,y,u,v=limits(r,image.shape,.09)
                    if u<=x or v<=y:
                        yield 0,0,np.zeros((4,0,0),np.float32),scores,(0,0,0,0)
                        continue
                    px=(np.arange(x,u,dtype=np.float32)+.5)*(zx*.25)+dx*.25-.5
                    py=(np.arange(y,v,dtype=np.float32)+.5)*(zy*.25)+dy*.25-.5
                    xx,yy=np.meshgrid(px,py)
                    block=cv2.remap(raw.transpose(1,2,0),xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                    l,t,a,b=limits(r,image.shape)
                    yield x,y,block.transpose(2,0,1),scores,(l-x,t-y,a-x,b-y)

    def predict(self,image,rows,tiles=True,rules=('fit',)):
        logits={name:[] for name in rules}
        with self.torch.inference_mode():
            for x,y,raw,scores,box in self.raw(image,rows,tiles):
                for name in rules:
                    best=select(raw,scores,box,name) if raw[0].size else raw[0]
                    logits[name].append((x,y,best))
        return {k:resolve(items,rows,image.shape) for k,items in logits.items()}


def infer(segmenter,detpath,base,seq,folder,tiles=True,rules=('fit',)):
    records=load(detpath)
    assert records['seq']==seq
    outputs={name:[] for name in rules}
    digest=hashlib.sha256()
    start=time.time()
    before=segmenter.encodings,segmenter.boxes
    with open_data(base,seq) as z:
        names=images(z,seq)
        assert len(names)==len(records['tracks'])
        for j,(name,rows) in enumerate(zip(names,records['tracks'])):
            b=z.read(name)
            digest.update(hashlib.sha256(b).digest())
            preds=segmenter.predict(decode(b,1),rows,tiles,rules) if rows else {k:[] for k in rules}
            for k,items in preds.items():
                assert len(items)==len(rows)
                outputs[k].append([pack(r[0],m) for r,m in zip(rows,items)])
    assert digest.hexdigest()==records['images_sha256']
    stats=dict(seq=seq,images_sha256=digest.hexdigest(),track_sha256=hashlib.sha256(detpath.read_bytes()).hexdigest(),
               tiles=tiles,encodings=segmenter.encodings-before[0],prompts=segmenter.boxes-before[1],
               weight_sha256=hashlib.sha256(WEIGHT.read_bytes()).hexdigest())
    for k,frames in outputs.items():
        dest=folder/k
        dest.mkdir(parents=True,exist_ok=True)
        dump(dict(**stats,rule=k,frames=frames),dest/(seq+'.json.gz'))
    print(seq,len(names),stats['encodings'],stats['prompts'],round(time.time()-start,2),'s',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='对自动跟踪框做批量车身分割')
    for key in ('data','tracks','output'):
        ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--keys',nargs='+',choices=PARTS['all'])
    ap.add_argument('--split',choices=PARTS,default='dev')
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--rules',nargs='+',choices=('single','best','fit'),default=['fit'])
    ap.add_argument('--resume',action='store_true')
    args=ap.parse_args()
    cv2.setNumThreads(1)
    net=Segmenter(args.device)
    for seq in args.keys or [k for k in PARTS[args.split] if k.startswith('K')]:
        dest=args.tracks/(seq+'.json.gz')
        if args.resume and all((args.output/r/dest.name).exists() for r in args.rules):
            assert all(load(args.output/r/dest.name)['track_sha256']==hashlib.sha256(dest.read_bytes()).hexdigest()
                       and load(args.output/r/dest.name)['tiles']==(not args.full) for r in args.rules)
            continue
        infer(net,dest,args.data,seq,args.output,not args.full,args.rules)
