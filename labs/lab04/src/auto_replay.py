"""[INPUT] 完整包内的逐帧候选、运动量及冻结的轨迹，均不含参考标注。
[OUTPUT] 依次重算检测融合和身份分配，核对每帧编号与坐标。
[POS] 不加载检测或分割网络。让使用者在没有原始视频时复现关联过程。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import hashlib
from pathlib import Path
from auto_detect import load,PARTS
from auto_fuse import fuse
from auto_motion import read_moves
from auto_predict import predict,METHODS
from auto_memory import VARIANTS,process
from traffic_data import ROOT

DATA=ROOT/'outputs/auto/records'


def replay(seq,methods,base=DATA):
    name=seq+'.json.gz'
    path=(base/'nano_extra' if seq in PARTS['extra'] else ROOT/'outputs/real/proposals')/name
    n=load(path)
    m=load(base/'medium'/name)
    assert n['seq']==m['seq']==seq
    assert n['images_sha256']==m['images_sha256']
    assert len(n['boxes'])==len(m['boxes'])
    flow=read_moves(base/'moves'/(seq+'.npz'),m['images_sha256'])
    merged=dict(seq=seq,images_sha256=m['images_sha256'],
                boxes=[fuse(x,y) for x,y in zip(m['boxes'],n['boxes'])])
    source={'joint':merged,'medium':m,'nano':n}
    count=0
    for method in dict.fromkeys(VARIANTS.get(name,name) for name in methods):
        record=predict(source[METHODS[method][0]],method,flow)
        for variant,parent in VARIANTS.items():
            if parent==method and variant in methods:
                replayed=process(record,variant)
                recorded=load(base/'tracks'/variant/name)
                assert replayed['tracks']==recorded['tracks'],(seq,variant)
                count+=sum(map(len,recorded['tracks']))
        file=base/'tracks'/method/name
        prior=load(file)
        for k,v in record.items():
            assert v==prior[k],(seq,method,k)
        if method=='flow' and seq.startswith('K'):
            pixel=load(base/'pixels'/name)
            assert pixel['track_sha256']==hashlib.sha256(file.read_bytes()).hexdigest()
            assert len(pixel['frames'])==len(record['tracks'])
            assert all([r[0] for r in rows]==[r[0] for r in masks]
                       for rows,masks in zip(record['tracks'],pixel['frames']))
        count+=sum(map(len,record['tracks']))
    print(seq,len(flow),'帧',len(methods),'种方法',count,'次输出一致。',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='从检测候选重新得到轨迹。需要完整工程 ZIP。')
    ap.add_argument('--keys',nargs='+',choices=PARTS['all'])
    ap.add_argument('--split',choices=PARTS,default='all')
    names=list(METHODS)+list(VARIANTS)
    ap.add_argument('--methods',nargs='+',choices=names,default=names)
    ap.add_argument('--records',type=Path,default=DATA)
    a=ap.parse_args()
    if not __debug__:
        ap.error('请关闭 Python 的优化模式')
    for seq in a.keys or PARTS[a.split]:
        replay(seq,a.methods,a.records)
