"""[INPUT] NYU Depth V2 原始 MAT、官方 splits.mat、本地 YOLO26n-depth。
[OUTPUT] 可中断续跑的 RGB-only 预测缓存，官方划分的每图统计和重叠核对。
[POS] 数据与模型分开。预测和训练阶段都不读取官方测试图的深度。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import hashlib
import time
from pathlib import Path
from zipfile import BadZipFile
import cv2
import h5py
import numpy as np
from scipy.io import loadmat
from multiscene import DATA, ROOT, METHODS, create_model, predict, write

NYU=ROOT/'results/nyu'
SPLIT_HASH='6e081404491a8bfba2f066beaa9713ef6046f9007aa5f799f2a350506a580cee'
def splits(folder):
    path=folder/'splits.mat'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SPLIT_HASH
    data=loadmat(path)
    groups={key:np.sort(data[key+'Ndxs'].astype(int).ravel()) for key in ('train','test')}
    assert len(groups['train'])==795 and len(groups['test'])==654
    np.testing.assert_array_equal(np.sort(np.r_[groups['train'],groups['test']]),np.arange(1,1450))
    return groups


def opened(folder):
    file=folder/'nyu_depth_v2_labeled.mat'
    assert file.stat().st_size==2972037809
    h=h5py.File(file,'r')
    assert h['images'].shape==(1449,3,640,480) and h['depths'].shape==(1449,640,480)
    return h


def room(h,j):
    ref=h['scenes'][j-1,0] if h['scenes'].shape[0]>1 else h['scenes'][0,j-1]
    return ''.join(chr(int(x)) for x in h[ref][()].ravel())


def bgr(h,j):
    frame=h['images'][j-1]
    return np.ascontiguousarray(frame[::-1].transpose(2,1,0))


def depth(h,j,key='depths'):
    return h[key][j-1].T.copy().astype(np.float64)


def cache_file(folder,j):
    return folder/'predictions'/f'{j:04}.npy'


def cached(folder,j):
    a=np.load(cache_file(folder,j),mmap_mode='r',allow_pickle=False)
    assert a.shape==(len(METHODS),480,640) and a.dtype==np.float32
    return a


def features(model,im,single=False):
    # 在原始 768 前向里读出冻结张量。不注册全局钩子，也不改变深度输出。
    from torch.nn.functional import adaptive_avg_pool2d
    if model.predictor is None:
        model.predict(np.zeros((48,64,3),np.uint8),imgsz=(768,768),device='cpu',verbose=False)
    head=model.predictor.model.backend.model.model[-1]
    assert type(head).__name__=='Depth'
    result={}
    def pool(key,v,h):
        result[key]=adaptive_avg_pool2d(v,(h,4*h//3))[0].float().cpu().numpy().astype('float16')
    def branch(module,inputs,output):
        if 'p3' not in result:
            for key,t,h in zip(('p3','p4','p5'),inputs[0],(48,24,12)):
                pool(key,t,h)
    def decode(module,inputs,out):
        if 'dec' not in result:
            pool('dec',out,48)
    hooks=[head.register_forward_hook(branch),head.head[2].register_forward_hook(decode)]
    try:
        a=predict(model,im,single=single)
    finally:
        for hook in hooks:
            hook.remove()
    assert set(result)=={'p3','p4','p5','dec'}
    assert all(np.isfinite(v).all() for v in result.values())
    return a,result


def summarized(a,im,features):
    def resize(img):
        return cv2.resize(img,(64,48),interpolation=cv2.INTER_AREA)
    result=dict(features)
    result['logp']=np.stack([np.log(resize(x)) for x in a])
    result['rgb']=resize(im[:,:,::-1]).transpose(2,0,1)
    return result


def reusable(folder,j,image):
    # 两份缓存分别原子替换。续跑前验证配对、原图与特征，坏帧就地重算。
    shapes={'p3':(64,48,64),'p4':(128,24,32),'p5':(256,12,16),'dec':(64,48,64)}
    try:
        a=cached(folder,j)
        if not (a.min()>0 and np.isfinite(a.max())):
            return False
        with np.load(cache_file(folder,j).with_suffix('.npz'),allow_pickle=False) as d:
            for key,want in summarized(a,image,{}).items():
                v=d[key]
                if v.dtype!=want.dtype or not np.array_equal(v,want):
                    return False
            for key,shape in shapes.items():
                v=d[key]
                if v.shape!=shape or v.dtype!=np.float16 or not np.isfinite(v).all():
                    return False
    except (AssertionError,ValueError,KeyError,EOFError,OSError,BadZipFile,TypeError):
        return False
    return True


def infer(folder,group):
    folds=splits(folder)
    ids=np.r_[folds['train'],folds['test']] if group=='all' else folds[group]
    (folder/'predictions').mkdir(exist_ok=True)
    model=create_model()
    start=time.perf_counter()
    done=0
    with opened(folder) as h:
        for j in ids:
            path=cache_file(folder,j)
            image=bgr(h,j)
            if path.exists() and path.with_suffix('.npz').exists() and reusable(folder,j,image):
                continue
            a,aux=features(model,image)
            small=summarized(a,image,aux)
            np.savez(path.with_suffix('.tmp.npz'),**small)
            path.with_suffix('.tmp.npz').replace(path.with_suffix('.npz'))
            assert a.shape==(5,480,640) and a.dtype==np.float32
            temp=path.with_suffix('.tmp.npy')
            np.save(temp,a)
            temp.replace(path)
            done+=1
            if done<=2 or done%25==0 or done==len(ids):
                print('完成',done,'当前帧',j,'用时',round(time.perf_counter()-start,2),flush=True)


def overlap(folder):
    # 仅以缩小的灰度 RGB 相关性复核重叠，不使用深度值。
    ids=splits(folder)
    def thumb(im):
        tiny=cv2.resize(im,(56,42),interpolation=cv2.INTER_AREA).astype(float).ravel()
        tiny-=tiny.mean()
        return tiny/(np.linalg.norm(tiny)+1e-12)
    with opened(folder) as h:
        rooms={i:room(h,i) for i in range(1,1450)}
        train=set(rooms[j] for j in ids['train'])
        test=set(rooms[j] for j in ids['test'])
        print('训练与测试场景数',len(train),len(test),'同名场景',len(train&test))
        assert train.isdisjoint(test), '训练和测试含相同房间，需复查'
        # Depth8 的 NYU 部分保留了彩色帧中心 561×427 的有效区。
        items=[]
        for j in range(1,1450):
            gray=cv2.cvtColor(bgr(h,j),cv2.COLOR_BGR2GRAY)
            items.append(thumb(gray[45:472,41:602]))
        items=np.stack(items)
        out=[]
        for p in sorted((DATA/'images').rglob('kv1_*.jpg')):
            x=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
            sim=items@thumb(x)
            j=1+int(sim.argmax())
            out.append(dict(original=p.stem,partition=p.parent.name,idx=j,
                split='test' if j in ids['test'] else 'train',room=rooms[j],
                correlation=sim[j-1],runner_up=np.partition(sim,-2)[-2]))
            print(out[-1])
        assert len(out)==4 and all(r['correlation']>.98 for r in out), '需人工检查相似度和裁剪'
        write(NYU/'overlap.csv',out)
        seen={r['room'] for r in out}
        write(NYU/'split.csv',[dict(idx=j,partition=part,room=rooms[j],
              shared=int(rooms[j] in seen)) for part in ids for j in ids[part]])


def cli():
    p=argparse.ArgumentParser(description='NYU Depth V2 归档离线复核')
    p.add_argument('task',choices=['cache','overlap'])
    p.add_argument('folder',type=Path,help='含 splits.mat 和 nyu_depth_v2_labeled.mat 的目录')
    p.add_argument('--group',choices=['train','test','all'],default='all')
    opt=p.parse_args()
    NYU.mkdir(exist_ok=True,parents=True)
    if opt.task=='cache':
        infer(opt.folder,opt.group)
    else:
        overlap(opt.folder)

if __name__=='__main__':
    cli()
