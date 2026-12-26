"""[INPUT] 原始图像、路侧 CSV 和车身实例 PNG，以及已生成的评分缓存。
[OUTPUT] 每段视频的帧数、目标数、逐帧图像与参考摘要和本地包摘要。
[POS] 从原始像素位置重建参考框，独立核对自动跟踪分母和取帧。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import hashlib
from pathlib import Path
from auto_detect import PARTS,load
from traffic_data import ROOT,files,open_data,save_csv,table
from traffic_inputs import observations


def file_hash(file):
    if not file.exists():
        return ''
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def audit(base,truth):
    weather={r['seq']:r['weather'] for r in table(ROOT/'outputs/real/inputs.csv')}
    records=[]
    seen=set()
    for key in PARTS['all']:
        group=next(s for s in ('dev','held','extra') if key in PARTS[s])
        reference=load(truth/(key+'.json.gz'))
        source=reference['source']
        raw={}
        for ident,t,box,_,_ in observations(base,key):
            i=t-1 if key[0]=='U' else t
            assert (i,ident) not in raw
            raw[i,ident]=box
        labels=reference['labels']
        checked={(i,k):tuple(r[:4]) for i,rows in enumerate(labels) for k,*r in rows}
        assert checked==raw and len(raw)==sum(map(len,labels)),key
        digest=hashlib.sha256()
        with open_data(base,key) as z:
            name,frames=files(z,key)
            assert name==source and len(frames)==len(labels)
            for frame in frames:
                b=hashlib.sha256(z.read(frame)).digest()
                assert b not in seen,(key,frame)
                digest.update(b)
                seen.add(b)
        assert digest.hexdigest()==reference['images_sha256']
        entry=dict(seq=key,source=source,weather=weather.get(key,''),frames=len(labels),
                   images_sha256=digest.hexdigest(),archive_sha256=file_hash(base/'selected'/(key+'.zip')),
                   split=group,objects=len({k for _,k in raw}),gt=len(raw),
                   empty=sum(not x for x in labels),reference_sha256=reference['reference_sha256'])
        print(key,entry['frames'],entry['objects'],entry['gt'],flush=True)
        records.append(entry)
    print('核对完成。',len(records),'个片段，',len(seen),'张不同图像。')
    return records


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='独立核对 81 段视频中的全部实例和原始帧')
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--truth',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    if not __debug__:
        ap.error('请关闭 Python 的优化模式')
    save_csv(a.output,audit(a.data,a.truth))
