"""[INPUT] 同一图像的两组独立预测，不使用任何参考信息。
[OUTPUT] 每帧合并的候选框。按置信度加权坐标，对无配对的候选降权。
[POS] 在分配编号之前融合。训练和评测集的判断步骤一致。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from auto_detect import load, dump, PARTS
from auto_track import overlap,detections


def fuse(one,two,solo=.56):
    a,b=[detections(v,.035,.73) for v in (one,two)]
    s=overlap(a,b)
    c1=(a[:,5]==1)|(a[:,5]==3)
    c2=(b[:,5]==1)|(b[:,5]==3)
    s=np.where((s>=.48)&(c1[:,None]==c2[None,:]),s,0.)
    iu,ju=linear_sum_assignment(s,maximize=True)
    useda,usedb=set(),set()
    out=[]
    for i,j in zip(iu,ju):
        if not s[i,j]:
            continue
        r,q=a[i],b[j]
        wa,wb=r[4],q[4]
        xy=(wa*r[:4]+wb*q[:4])/(wa+wb)
        out.append([*xy,.5*(wa+wb),r[5] if wa>=wb else q[5]])
        useda.add(i)
        usedb.add(j)
    for available,used in ((a,useda),(b,usedb)):
        out.extend([*r[:4],r[4]*solo,r[5]] for i,r in enumerate(available) if i not in used)
    return [[*[round(float(t),2) for t in r[:4]],round(float(r[4]),5),int(r[5])]for r in sorted(out,key=lambda x:-x[4])]


def merge(one,two,dest,seq,solo=.56):
    records=[load(Path(d)/(seq+'.json.gz')) for d in (one,two)]
    a,b=records
    for k in ('seq','images_sha256'):
        assert a[k]==b[k]
    assert a['seq']==seq and len(a['boxes'])==len(b['boxes'])
    views=[{k:v for k,v in r.items() if k!='boxes'} for r in records]
    out=[fuse(x,y,solo) for x,y in zip(a['boxes'],b['boxes'])]
    dump(dict(seq=seq,images_sha256=a['images_sha256'],views=views,solo=solo,boxes=out),dest)
    print(seq,len(out),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--first',type=Path,required=True)
    cli.add_argument('--second',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--split',choices=PARTS,default='dev')
    cli.add_argument('--solo',type=float,default=.56)
    cli.add_argument('--resume',action='store_true')
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for key in PARTS[args.split]:
        path=args.output/(key+'.json.gz')
        if not args.resume or not path.exists():
            merge(args.first,args.second,path,key,args.solo)
