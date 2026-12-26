"""[INPUT] 分开的打分分片，其中有逐帧编号配对、报警与参考轨迹计数。
[OUTPUT] 每种方法的复核记录和按视频、分组、车辆、报警汇总的 CSV。
[POS] 仅读评分记录。完整工程可选另存原始预测，不打包上游参考标注。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from collections import defaultdict
from pathlib import Path
from auto_detect import PARTS,load,dump
from auto_score import combine
from traffic_metrics import save

TRACKERS=('nano','medium','dual','velocity','flow','sensitive')
ADDITIONAL=('memory','sensitive_memory')


def split_of(seq):
    return next(name for name in ('dev','held','extra') if seq in PARTS[name])


def alarm_rows(parent,events):
    links=dict(events['3'])
    marks=set(links.values())
    for i,(truth,t,d,x,u) in enumerate(events['truth']):
        if i in links:
            j,s,_,_,_=events['reported'][links[i]]
            yield dict(parent,gt=truth,track=j,reference=t,alarm=s,direction=d,status='tp',error=s-t)
        else:
            yield dict(parent,gt=truth,track=None,reference=t,alarm=None,direction=d,status='fn',error=None)
    for j,(idx,t,d,x,u) in enumerate(events['reported']):
        if j not in marks:
            yield dict(parent,gt=None,track=idx,reference=None,alarm=t,direction=d,status='fp',error=None)


def tables(method,record,rows):
    groups=defaultdict(list)
    for seq,item in record.items():
        assert seq==item['seq']
        group=split_of(seq)
        dataset='UA-DETRAC' if seq[0]=='U' else 'KITTI-MOTS'
        tag=dict(split=group,dataset=dataset,method=method)
        keys=dict(tag,seq=seq)
        stat=item['counts']
        assert len(item['audit'])==stat['frames']
        groups[group,dataset].append(item)
        rows['videos'].append(dict(keys,**stat,
                                   mask_iou_sum=item.get('mask_iou_sum'),segments=item.get('segments'),
                                   encodings=item.get('encodings'),prompts=item.get('prompts')))
        rows['vehicles'].extend(dict(keys,**r) for r in item['vehicles'])
        if item['events']:
            rows['alarms'].extend(alarm_rows(keys,item['events']))
        for idx,t,count,hit,before,kept in item['occlusion']:
            rows['recovery'].append(dict(keys,vehicle=idx,end=t,duration=count,matched=hit,
                                          before=before,kept=kept))
    for (split,ds),group in groups.items():
        tally=combine([item['counts'] for item in group])
        extra={}
        for field in ('segments','encodings','prompts','mask_iou_sum'):
            extra[field]=sum(item[field] for item in group) if field in group[0] else None
        extra['all_mask_iou']=extra['mask_iou_sum']/tally['gt'] if extra['mask_iou_sum'] is not None else None
        rows['summary'].append(dict(split=split,dataset=ds,method=method,**tally,**extra))


def main():
    ap=argparse.ArgumentParser(description='从打分记录生成可复核的汇总表')
    ap.add_argument('--input',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--split',choices=PARTS,default='all')
    ap.add_argument('--boxes-only',action='store_true')
    ap.add_argument('--memory',action='store_true',help='一并导出原地停留车辆的编号恢复对照')
    a=ap.parse_args()
    rows=defaultdict(list)
    folder=a.output/'matches'
    folder.mkdir(parents=True,exist_ok=True)
    trackers=TRACKERS+(ADDITIONAL if a.memory else ())
    for method in trackers+(() if a.boxes_only else ('rect','mask')):
        keys=[k for k in PARTS[a.split] if method in trackers or k[0]=='K']
        record={seq:load(a.input/method/(seq+'.json.gz')) for seq in keys}
        tables(method,record,rows)
        dump(record,folder/(method+'.json.gz'))
        print(method,len(record),flush=True)
        del record
    for stem,items in rows.items():
        if items:
            save(a.output/(stem+'.csv'),items)


if __name__=='__main__':
    main()
