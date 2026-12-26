"""[INPUT] 工程保存的候选、逐帧预测、掩膜与打分证据。
[OUTPUT] 原图摘要到评分表的双向核对、重复编号与课程越线检查。
[POS] 仅标准库。与 auto_check 的计分复算分开，用于核对完整工程内的原始记录。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from collections import Counter
from pathlib import Path
import argparse
import base64
import gzip
import hashlib
import json
from auto_check import read,DATA,BASE


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):
            h.update(part)
    return h.hexdigest()


def load(file):
    with gzip.open(file,'rt',encoding='utf8')as z:
        return json.load(z)


def pixels(row):
    _,x,y,w,h,body=row
    assert min(x,y,w,h)>=0
    packed=base64.b64decode(body,validate=True)
    assert len(packed)==(w*h+7)//8
    assert not (w*h%8 and packed[-1] & ((1<<(8-w*h%8))-1))
    return sum(bin(b).count('1') for b in packed)


def packet(folder,course=False):
    record=load(folder/'video.json.gz')
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf8'))
    assert meta==record['info'] and len(record['frames'])==meta['frames']
    if course:
        assert digest(BASE/'data/traffic_clip.mp4')==meta['input_sha256']
    if meta.get('uses_masks'):
        assert meta['mobile_sam_sha256']==digest(BASE/'MobileSAM/weights/mobile_sam.pt')
    for detector in meta['detections']:
        assert digest(BASE/'detector'/detector['model'])==detector['weights_sha256']
    positions=read(folder/'observations.csv')
    events=read(folder/'crossings.csv')
    assert len(positions)==meta['observations'] and len(events)==meta['alarms']
    emitted=set()
    history={}
    seen=Counter()
    j=0
    for t,f in enumerate(record['frames']):
        assert len(set(r['id']for r in f['rows']))==len(f['rows'])
        assert [r['id']for r in f['rows']]==[m[0]for m in f['masks']]
        alarms=[]
        for row,m in zip(f['rows'],f['masks']):
            k=row['id']
            assert row['frame']==t and row['area']==pixels(m)
            assert {a:'' if v is None else str(v) for a,v in row.items()}==positions[j]
            seen[k]+=1
            j+=1
            if row['center_y'] is None:
                continue
            side=row['center_y']-meta['line']
            if k not in history:
                if side:
                    history[k]=side
            elif side*history[k]<=0 and k not in emitted:
                emitted.add(k)
                alarms.append((k,'up' if history[k]>0 else 'down'))
        assert alarms==[(e['id'],e['direction']) for e in f['alarms']]
        for e in f['alarms']:
            assert e['frame']==t and abs(e['time_s']-t/meta['fps'])<=.00001
            assert {k:str(v)for k,v in e.items()} in events
    assert len(seen)==meta['identities'] and j==len(positions)
    assert len(emitted)==len(events)
    return meta


def verify(root):
    entries=read(root/'inputs.csv')
    inputs={r['seq']:r for r in entries}
    assert len(inputs)==len(entries)==81
    assert len({r['images_sha256'] for r in entries})==len(inputs)
    expected={r['method']for r in read(root/'summary.csv')}
    assert expected==set('nano medium dual velocity flow sensitive memory sensitive_memory rect mask'.split())
    dir0=root/'records'
    weights={k:digest(BASE/'detector'/k) for k in ('yolo26n.pt','yolo26m.pt')}
    sam=digest(BASE/'MobileSAM/weights/mobile_sam.pt')
    for seq,r in inputs.items():
        name=seq+'.json.gz'
        nn=dir0/'nano_extra' if r['split']=='extra' else root.parent/'real/proposals'
        for orig in (nn,dir0/'medium'):
            data=load(orig/name)
            assert data['images_sha256']==r['images_sha256']
            assert weights[data['model']]==data['weights_sha256']
            assert len(data['boxes'])==int(r['frames'])
        assert (dir0/'moves'/(seq+'.npz')).is_file()
    for method in sorted(expected):
        dataset=load(root/'matches'/(method+'.json.gz'))
        possible={k for k in inputs if k.startswith('K') or method not in ('mask','rect')}
        assert set(dataset)==possible
        for key,v in dataset.items():
            name=key+'.json.gz'
            meta=inputs[key]
            assert v['image']==meta['images_sha256'] and v['reference']==meta['reference_sha256']
            for k in ['gt','frames','objects']:
                assert int(meta[k])==v['counts'][k]
            det=dir0/'tracks'/v['method']/name
            assert digest(det)==v['prediction_sha256']
            result=load(det)
            assert result['seq']==key and result['images_sha256']==v['image']
            pred=result['tracks']
            assert len(pred)==int(meta['frames'])==len(v['audit'])
            for rows,fr in zip(pred,v['audit']):
                assert [r[0] for r in rows]==fr['p']
            if 'prior' in result:
                original=load(dir0/'tracks'/result['prior']/name)['tracks']
                assert all([r[1:]for r in a]==[r[1:]for r in b]for a,b in zip(pred,original))
            if method=='mask':
                file=dir0/'pixels'/name
                assert v['mask_sha256']==digest(file)
                raw=load(file)
                assert raw['weight_sha256']==sam and raw['rule']=='single' and raw['tiles']
                assert raw['track_sha256']==v['prediction_sha256'] and raw['images_sha256']==v['image']
                assert len(raw['frames'])==len(pred)
                assert raw['prompts']==sum(map(len,pred))
                assert all([r[0] for r in masks]==[r[0]for r in rows]
                           for masks,rows in zip(raw['frames'],pred))
                assert sum(pixels(row)for masks in raw['frames'] for row in masks)==v['pixel_count']
        print('已核对',method,len(dataset),'段。',flush=True)
        del dataset
    for folder in ('demo','mps','mixed'):
        a=packet(root/folder,course=folder!='mixed')
        print(folder,a['frames'],'帧，',a['observations'],'次输出。')

    def observations(folder):
        table=read(root/folder/'observations.csv')
        return {(r['frame'],r['id']):(float(r['center_x']),float(r['center_y'])) for r in table}
    def events(folder):
        return [(r['frame'],r['id'],r['direction']) for r in read(root/folder/'crossings.csv')]
    cpu,mps=observations('demo'),observations('mps')
    assert len(cpu)==705 and cpu.keys()==mps.keys() and events('demo')==events('mps')
    distances=[((x-mps[k][0])**2+(y-mps[k][1])**2)**.5 for k,(x,y) in cpu.items()]
    print('课程录像设备对照。质心平均相差 %.3f 像素，最大 %.3f 像素。'%
          (sum(distances)/len(distances),max(distances)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description='核对完整包的原始预测与评分文件')
    p.add_argument('--results',type=Path,default=DATA)
    a=p.parse_args()
    if not __debug__:
        p.error('请关闭 Python 的优化模式')
    verify(a.results)
