"""[INPUT] NYU 官方训练组、冻结的 YOLO26n-depth 特征和米制预测。
[OUTPUT] 训练房间上的选型表、全局倍率、非 pickle 参数文件。
[POS] 只读训练分组。与 nyu_eval.py 的推理缓存、score_nyu.py 的逐图评价解耦。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from nyu_eval import NYU, METHODS, splits, opened, cache_file, depth, room, write

# 主输出均在 48×64 网格上预测对数校正量，回到原分辨率后再乘到原始深度。
SEED=61226
CHANNELS={'p3':64,'p4':128,'p5':256,'dec':64}
MODES=('single','fusion')
EPOCHS=22
BATCH=16


def fix(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)


def reduce2(x):
    c,h,w=x.shape
    return x.reshape(c,h//2,2,w//2,2).mean(axis=(2,4),dtype=np.float32)


def unpack_file(obj):
    # 浅层通道先在空间上缩小，降低内存消耗。颜色和预测保留较密网格。
    return dict(p3=reduce2(obj['p3']),dec=reduce2(obj['dec']),
        p4=obj['p4'].astype(np.float32),p5=obj['p5'].astype(np.float32),
        rgb=obj['rgb'].astype(np.float32)/255.,logp=obj['logp'].astype(np.float32))


def load_small(folder,i):
    with np.load(cache_file(folder,i).with_suffix('.npz'),allow_pickle=False) as d:
        return unpack_file(d)


def batchify(items):
    return {k:torch.from_numpy(np.stack([d[k] for d in items])) for k in items[0]}


def training(folder,exclude=()):
    ids=splits(folder)['train']
    assert len(ids)==795
    photos=[];names=[];included=[]
    with opened(folder) as h:
        for idx in ids:
            scene=room(h,idx)
            if scene in exclude:
                continue
            included.append(idx)
            a=load_small(folder,idx)
            z=depth(h,idx)
            assert np.all(np.isfinite(z)) and z.min()>0
            a['z']=cv2.resize(z.astype('float32'),(64,48),interpolation=cv2.INTER_AREA)[None]
            photos.append(a)
            names.append(scene)
    assert not set(names).intersection(exclude)
    return np.array(included),names,batchify(photos)


class Block(nn.Sequential):
    def __init__(self,in_dim,out_dim,k=1):
        super().__init__(nn.Conv2d(in_dim,out_dim,k,padding=k//2),nn.SiLU())


class Calibration(nn.Module):
    """学习有界的相对校正，保留原始深度中的高频边界。"""
    def __init__(self,mode):
        super().__init__()
        assert mode in MODES
        self.mode=mode
        for k,n in CHANNELS.items():
            self.register_buffer(k+'_mean',torch.zeros(1,n,1,1))
            self.register_buffer(k+'_std',torch.ones(1,n,1,1))
        self.project=nn.ModuleDict({k:Block(n,12) for k,n in CHANNELS.items()})
        self.spatial=nn.Sequential(nn.Dropout2d(.12),Block(48,24,3),Block(24,16,3))
        self.context=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Dropout(.12),nn.Linear(24,8))
        self.residual=nn.Sequential(Block(16+8+9+(4 if mode=='fusion' else 0),24),
                                    Block(24,16,3),nn.Conv2d(16,1,1))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        y,x=torch.meshgrid(torch.linspace(-1,1,48),torch.linspace(-1,1,64),indexing='ij')
        self.register_buffer('xy',torch.stack([x,y,x*x+y*y])[None])

    @torch.no_grad()
    def stats(self,data,subset):
        # 每一次拟合都只从当次训练房间计算归一化统计。
        for k in CHANNELS:
            blocks=[data[k][idx] for idx in subset.split(32)]
            mu=sum(q.sum((0,2,3),keepdim=True) for q in blocks)
            count=len(subset)*data[k].shape[-2]*data[k].shape[-1]
            mu/=count
            variance=sum((q-mu).square().sum((0,2,3),keepdim=True) for q in blocks)/count
            getattr(self,k+'_mean').copy_(mu)
            getattr(self,k+'_std').copy_(variance.sqrt().clamp(min=.001))
            del blocks

    def forward(self,features):
        chips=[]
        for k in CHANNELS:
            x=(features[k]-getattr(self,k+'_mean'))/getattr(self,k+'_std')
            y=self.project[k](x.clamp(-6,6))
            if k=='p5':
                y=F.interpolate(y,(24,32),mode='bilinear',align_corners=False)
            chips.append(y)
        t=torch.cat(chips,1)
        context=self.context(t.mean((-1,-2)))[:,:,None,None].expand(-1,-1,48,64)
        spatial=F.interpolate(self.spatial(t),(48,64),mode='bilinear',align_corners=False)
        p=features['logp']
        base=p[:,:1] if self.mode=='single' else p[:,(0,2,4)].mean(1,keepdim=True)
        rel=base-base.mean((-1,-2),keepdim=True)
        edge=base-F.avg_pool2d(base,5,stride=1,padding=2,count_include_pad=False)
        planes=[spatial,context,self.xy.expand(len(p),-1,-1,-1),2*features['rgb']-1,base-1,rel,edge]
        if self.mode=='fusion':
            planes.append((p[:,1:]-p[:,:1])*2.)
        change=self.residual(torch.cat(planes,1)).tanh()
        return base,change


def batches(data,indices):
    for block in indices.split(BATCH):
        yield {k:t.index_select(0,block) for k,t in data.items()}


@torch.no_grad()
def validate(model,data,dev):
    model.eval()
    errors=[]
    baseline=[]
    for x in batches(data,dev):
        base,delta=model(x)
        err=((base+delta).exp()-x['z']).abs()
        errors.extend(err.mean((1,2,3)).tolist())
        baseline.extend((base.exp()-x['z']).abs().mean((1,2,3)).tolist())
    return float(np.mean(errors)),float(np.mean(baseline))


def train_once(data,idx,dev,mode,count,seed):
    fix(seed)
    model=Calibration(mode)
    model.stats(data,idx)
    opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.018)
    history=[]
    for epoch in range(1,count+1):
        model.train()
        # 轮次上限固定，最后用所有训练房间重训时只截断训练轮次。
        lr=.00012+.00148*(1+math.cos(math.pi*(epoch-1)/EPOCHS))/2
        for group in opt.param_groups:group['lr']=lr
        loss_sum=0.
        for x in batches(data,idx[torch.randperm(len(idx))]):
            base,delta=model(x)
            pred=base+delta
            residual=pred.exp()-x['z']
            loss=(residual.square()+.0004).sqrt().mean()
            loss=loss+.45*F.l1_loss(pred,x['z'].log())+.025*delta.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            loss_sum+=float(loss.detach())*len(pred)
        row=dict(model=mode,seed=seed,epoch=epoch,training=len(idx),loss=loss_sum/len(idx))
        if dev is not None:
            mae,raw=validate(model,data,dev)
            row.update(development=len(dev),dev_mae=mae,dev_raw=raw)
        history.append(row)
        print(mode,seed,epoch,round(row['loss'],5),'dev',round(row.get('dev_mae',0.),5),flush=True)
    return model.eval(),history


def store(model,path):
    np.savez_compressed(path,**{k:v.detach().numpy() for k,v in model.state_dict().items()})


def restore(mode,path):
    net=Calibration(mode)
    with np.load(path,allow_pickle=False) as state:
        net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()},strict=True)
    return net.eval()


def partition(names):
    # 先按房间名分组，再按字典序每五个房间留一个作开发集。
    dev=set(sorted(set(names))[::5])
    train=torch.tensor([i for i,r in enumerate(names) if r not in dev])
    held=torch.tensor([i for i,r in enumerate(names) if r in dev])
    assert len(train)+len(held)==len(names)
    return train,held


def main(folder,external=False):
    fix(SEED)
    dest=NYU/'external' if external else NYU
    dest.mkdir(parents=True,exist_ok=True)
    exclude=set()
    if external:
        with (NYU/'overlap.csv').open(encoding='utf-8-sig') as fp:
            exclude={r['room'] for r in csv.DictReader(fp)}
        assert exclude
    ids,names,data=training(folder,exclude)
    print('实际训练帧',len(ids),'排除房间',len(exclude),flush=True)
    fit,dev=partition(names)
    write(dest/'development.csv',[dict(idx=i,room=name,role='dev' if j in dev else 'fit')
                                 for j,(i,name) in enumerate(zip(ids,names))])
    history=[];trained=[];epochs={}
    for mode in MODES:
        _,rows=train_once(data,fit,dev,mode,EPOCHS,SEED)
        history.extend(rows)
        epochs[mode]=min(rows,key=lambda r:r['dev_mae'])['epoch']
        write(dest/'history.csv',history)
    for mode in MODES:
        for seed in (SEED,SEED+1):
            model,rows=train_once(data,torch.arange(len(ids)),None,mode,epochs[mode],seed)
            trained.extend(rows)
            file=dest/f'{mode}_{seed}.npz'
            store(model,file)
            duplicate=restore(mode,file)
            sample=next(batches(data,fit[:2]))
            with torch.no_grad():
                torch.testing.assert_close(model(sample)[1],duplicate(sample)[1],rtol=0,atol=0)
    write(dest/'refit.csv',trained)
    cfg=dict(modes=MODES,epochs=epochs,seeds=[SEED,SEED+1],fit=len(fit),dev=len(dev),
             training=len(ids),rooms=len(set(names)),excluded=sorted(exclude),resolution=[48,64],methods=METHODS)
    (dest/'config.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='仅使用 NYU 官方训练房间拟合校准分支')
    parser.add_argument('folder',type=Path)
    parser.add_argument('--external',action='store_true',help='排除 Depth8 中出现过的房间后重新训练')
    options=parser.parse_args()
    main(options.folder,options.external)
