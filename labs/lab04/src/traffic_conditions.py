"""[INPUT] UA-DETRAC 训练 XML、KITTI 原跟踪标注、已经生成的逐帧得分。
[OUTPUT] 天气、遮挡关系、遮挡等级、恢复事件的分组复核。
[POS] 独立离线分组。所有标注均在预测完成后读取，不进入跟踪器。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import csv
import gzip
import io
import itertools
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
from traffic_metrics import BASE, OLD, save, read, mean, cross_summary

COLUMNS = 'seq vehicle frame weather camera group match relation'.split()


def ua(video,z):
    name = video['source'].split('MVI_')[-1]
    path, = [p for p in z.namelist() if p.endswith('/MVI_'+name+'.xml') and 'Train-Annotations-XML' in p]
    xml = ET.fromstring(z.read(path))
    assert xml.get('name')=='MVI_'+name
    info = xml.find('sequence_attribute')
    weather = info.get('sence_weather',info.get('scene_weather','unknown'))
    camera = info.get('camera_state','unknown')
    out = {}
    for frame in xml.findall('frame'):
        idx = int(frame.get('num'))
        if idx>200:
            continue
        targets = {int(t.get('id')):t for t in frame.findall('target_list/target')}
        participants = set()
        for ident,t in targets.items():
            for mark in t.findall('occlusion/region_overlap'):
                # 仅识别参与标注关系的双方，不推断前后顺序。
                peer = int(mark.get('occlusion_id'))
                if peer in targets and peer!=ident:
                    participants.update([ident,peer])
        for ident,t in targets.items():
            b = t.find('box')
            x,y,w,h = (float(b.get(k)) for k in ('left','top','width','height'))
            out[ident,idx] = ((max(x,0),max(y,0),min(x+w,959),min(y+h,539)),
                              'pair' if ident in participants else 'no_pair')
    return weather,camera,out


def kitti(video,z):
    out = {}
    for line in z.read('training/label_02/'+video['source']+'.txt').decode().splitlines():
        row = line.split()
        if row[2]!='Car':
            continue
        dest = int(row[1])+1000,int(row[0])
        assert dest not in out and row[4] in ('0','1','2','3')
        out[dest] = tuple(map(float,row[6:10])),row[4]
    return '', 'onboard', out


def join(data,root):
    meta = {r['seq']:r for r in read(root/'manifest.csv') if r['method']==OLD}
    text = io.StringIO()
    w = csv.writer(text,lineterminator='\n')
    w.writerow(COLUMNS)
    index = []
    with (ZipFile(data/'ua_train_xml.zip') as z1, ZipFile(data/'data_tracking_label_2.zip') as z2,
          gzip.open(root/'frames'/(OLD+'.csv.gz'),'rt') as f):
        for seq,rows in itertools.groupby(csv.DictReader(f),lambda x:x['seq']):
            rec = meta[seq]
            road = seq.startswith('U')
            weather,cam,groups = ua(rec,z1) if road else kitti(rec,z2)
            matched = total = 0
            for r in rows:
                tid,i = int(r['vehicle']),int(r['frame'])
                x,y,u,v = (float(r['g'+a]) for a in 'xyuv')
                entry = groups.get((tid,i))
                overlap = 0.
                group,relation = 'missing','missing'
                if entry:
                    (a,b,c,d),relation = entry
                    common = max(0,min(c,u)-max(x,a))*max(0,min(d,v)-max(y,b))
                    # 路侧框允许数值取整。车载可见掩膜只要求过半外接框落在原目标框内。
                    overlap = common/((u-x)*(v-y)+(c-a)*(d-b)-common if road else (u-x)*(v-y))
                    if overlap>=(.90 if road else .50):
                        group = relation
                        matched += 1
                w.writerow([seq,tid,i,weather,cam,group,round(overlap,6),relation])
                total += 1
            index.append(dict(seq=seq,source=rec['source'],split=rec['split'],weather=weather,
                              camera=cam,including_seed=total,aligned=matched,unmatched=total-matched))
    (root/'frame_conditions.csv.gz').write_bytes(gzip.compress(text.getvalue().encode(),mtime=0,compresslevel=7))
    save(root/'alignment.csv',index)


def visible_events(rows):
    count = 0
    prior = None
    for j,(frame,group,iou) in enumerate(rows):
        if prior!=frame-1:
            count = 0
        if group in ('1','2'):
            count += 1
        else:
            if group=='0' and count>=3:
                window = [v for t,g,v in rows[j:j+5] if t<frame+5]
                yield (frame,count,*[int(v>=.5) for v in (iou,max(window))],int(len(window)==5),iou)
            count = 0
        prior = frame


def summarize_conditions(root,dst):
    groups,events,returns,weather_rows = [],[],[],[]
    weather = {r['seq']:r['weather'] for r in read(root/'alignment.csv')}
    tracks = read(root/'tracks.csv')
    for t in tracks:
        for f in ('line_eligible','gt','alarm'):
            t[f] = int(t[f]) if t[f] else None
    splits = {r['seq']:r['split'] for r in tracks}
    methods = list(dict.fromkeys(r['method'] for r in tracks))
    for method in methods:
        stats = defaultdict(list)
        with gzip.open(root/'frames'/(method+'.csv.gz'),'rt') as scored, gzip.open(root/'frame_conditions.csv.gz','rt') as context:
            paired = itertools.zip_longest(csv.DictReader(scored),csv.DictReader(context))
            for (key,vehicle),block in itertools.groupby(paired,lambda pair:(pair[0]['seq'],pair[0]['vehicle'])):
                rows = []
                split = splits[key]
                for r,c in block:
                    assert all(r[f]==c[f] for f in ('seq','vehicle','frame'))
                    group = c['group']
                    iou = float(r['iou'])
                    rows.append((int(r['frame']),group,iou))
                    if r['seed']=='0':
                        stats[split,key[0],group].append((key,vehicle,iou))
                if key[0]=='K':
                    for start,n,first,best,complete,score in visible_events(rows):
                        events.append(dict(split=split,method=method,seq=key,vehicle=vehicle,first_clear=start,
                                           duration=n,first_ok=first,within5_ok=best,complete5=complete,first_iou=score))
        for (split,dataset,group),values in sorted(stats.items()):
            groups.append(dict(split=split,method=method,dataset=dataset,group=group,frames=len(values),
                               tracks=len(set((s,t) for s,t,_ in values)),
                               frame_iou=mean([v for _,_,v in values]),
                               success50=mean([int(v>=.5) for _,_,v in values])))
        for split in sorted(set(splits.values())):
            subset = [x for x in events if x['method']==method and x['split']==split]
            returns.append(dict(split=split,method=method,events=len(subset),
                                tracks=len(set((x['seq'],x['vehicle']) for x in subset)),
                                first_iou=mean([x['first_iou'] for x in subset]),
                                first_ok=sum(x['first_ok'] for x in subset),
                                within5_ok=sum(x['within5_ok'] for x in subset),
                                complete5=sum(x['complete5'] for x in subset),
                                complete5_ok=sum(x['within5_ok'] for x in subset if x['complete5'])))
            for condition in sorted(set(weather.values())-{''}):
                subset = [r for r in tracks if r['split']==split and r['method']==method
                          and weather[r['seq']]==condition]
                if subset:
                    weather_rows.append(dict(split=split,method=method,weather=condition,
                                             videos=len(set(x['seq'] for x in subset)),tracks=len(subset),
                                             track_iou=mean([float(r['iou']) for r in subset]),
                                             sustained=sum(int(r['sustained']) for r in subset),
                                             **cross_summary(subset,3)))
    save(dst/'occlusion.csv',groups)
    save(dst/'weather.csv',weather_rows)
    save(dst/'clear_events.csv',events,'split method seq vehicle first_clear duration first_ok within5_ok complete5 first_iou'.split())
    save(dst/'clear_summary.csv',returns)


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--data',type=Path)
    arg.add_argument('--output',type=Path,default=BASE)
    args = arg.parse_args()
    if args.data:
        join(args.data,args.output)
        summarize_conditions(args.output,args.output)
    else:
        with tempfile.TemporaryDirectory() as stage:
            summarize_conditions(args.output,Path(stage))
            for f in Path(stage).iterdir():
                assert f.read_bytes()==(args.output/f.name).read_bytes(),f.name
    print('天气与遮挡分组已核对。')
