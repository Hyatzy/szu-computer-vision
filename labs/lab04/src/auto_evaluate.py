"""[INPUT] 先产生并落盘的自动跟踪结果、独立参考缓存、可选的像素预测。
[OUTPUT] 逐视频配对和计分分片。归并前保留预测输入的校验值。
[POS] 只打开目标预测，绝不调用跟踪器或分割器修改输出。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import hashlib
from pathlib import Path
from auto_detect import PARTS,load,dump
from auto_score import evaluate
from auto_pixel import PixelScores


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(seq,ref,detpath,measurement,instances=None,pixels=None):
    result=load(detpath)
    assert seq==ref['seq']==result['seq']
    assert result['images_sha256']==ref['images_sha256']
    assert result['method']==detpath.parent.name
    pred=result['tracks']
    for rows in pred:
        assert all(r[0]>0 and r[3]>r[1] and r[4]>r[2] and 0<=r[5]<=1 for r in rows)
    mask=measurement!='box'
    pixel=None
    if mask:
        assert seq[0]=='K'
        pixel=PixelScores(instances,seq,pixels)
        if pixels:
            assert pixel.pred['seq']==seq and pixel.pred['track_sha256']==digest(detpath)
            assert len(pixel.pred['frames'])==len(pred)
    counts,detail=evaluate(ref,pred,details=True,override=pixel)
    for r,f in zip(ref['labels'],detail['audit']):
        f['small']=[i for i,x,y,u,v,_ in r if min(u-x,v-y)<24]
        if seq[0]=='K':
            f['oc']=[row[-1] for row in r]
    record=dict(seq=seq,method=result['method'],dataset='road' if seq[0]=='U' else 'car',
                mode=measurement,reference=ref['reference_sha256'],image=result['images_sha256'],
                prediction_sha256=digest(detpath),counts=counts,**detail)
    if mask:
        assert pixel.count==counts['gt']
        record['mask_iou_sum']=round(pixel.total,7)
        record['segments']=pixel.nonempty
        record['pixel_count']=pixel.pixel_count
        record['optimal']=pixel.mask_rows
        if pixels:
            record['mask_sha256']=digest(pixels)
            record['encodings']=pixel.pred['encodings']
            record['prompts']=pixel.pred['prompts']
        pixel.close()
    return record


def main():
    ap=argparse.ArgumentParser(description='仅在预测生成后用参考标注计分')
    ap.add_argument('--truth',type=Path,required=True)
    ap.add_argument('--tracks',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--split',choices=PARTS,default='dev')
    ap.add_argument('--keys',nargs='+',choices=PARTS['all'])
    ap.add_argument('--methods',nargs='+',default=['nano','medium','dual','velocity','flow','sensitive'])
    ap.add_argument('--pixels',type=Path)
    ap.add_argument('--instances',type=Path)
    args=ap.parse_args()
    if bool(args.pixels)!=bool(args.instances):
        ap.error('像素评测同时需要 --pixels 与 --instances')
    for seq in args.keys or PARTS[args.split]:
        stem=seq+'.json.gz'
        ref=load(args.truth/stem)
        todo=[(name,'box',None) for name in args.methods]
        if args.pixels and seq[0]=='K':
            todo.extend([('flow','rect',None),('flow','mask',args.pixels/stem)])
        for name,metric,path in todo:
            record=check(seq,ref,args.tracks/name/stem,metric,args.instances,path)
            dest=args.output/(name if metric=='box' else metric)
            dest.mkdir(parents=True,exist_ok=True)
            dump(record,dest/stem)
        print(seq,len(todo),'completed',flush=True)


if __name__=='__main__':
    main()
