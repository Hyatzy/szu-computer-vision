"""[INPUT] UA-DETRAC 片段的自动跟踪框与这些框生成的二值掩膜。
[OUTPUT] 所有新旧编号的轨迹、首次分割质心越线、可见帧数与缺失记录，可选渲染路口视频。
[POS] 只重放图像算法的输出，不按参考身份指定车辆或筛选越线。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from auto_detect import load
from auto_video import Crossing,centroid,EVENTS
from auto_segment import unpack
from traffic_data import ROOT,save_csv

RESULT=ROOT/'outputs/auto'


def export(tracks,pixels,folder,data=None,video=None):
    poses=load(tracks)
    masks=load(pixels)
    assert masks['track_sha256']==hashlib.sha256(tracks.read_bytes()).hexdigest()
    assert poses['images_sha256']==masks['images_sha256']
    assert poses['seq']==masks['seq'] and poses['seq'].startswith('U')
    assert len(poses['tracks'])==len(masks['frames'])
    clock=Crossing(270)
    obs=[]
    history=defaultdict(list)
    demo=[]
    for t,(current,packed) in enumerate(zip(poses['tracks'],masks['frames'])):
        assert [r[0] for r in current]==[m[0] for m in packed]
        first=len(clock.alarms)
        visible=[]
        for row,m in zip(current,packed):
            k=row[0]
            x,y,area=centroid(unpack(m))
            side=clock.update(t,25,k,x,y)
            rec=dict(frame=t,source=t+1,id=k,score=row[5],label=row[6],area=area,side=side,
                     center_x=None if x is None else round(x,4),center_y=None if y is None else round(y,4))
            obs.append(rec)
            history[k].append(rec)
            if video:
                from auto_video import CATEGORIES
                visible.append(dict(rec,confidence=row[5],class_id=row[6],name=CATEGORIES[row[6]],
                                    x1=row[1],y1=row[2],x2=row[3],y2=row[4]))
        if video:
            demo.append(dict(rows=visible,masks=packed,alarms=clock.alarms[first:]))
    assert sum(len(f) for f in poses['tracks'])==masks['prompts']==len(obs)
    marks={e['id']:e['frame'] for e in clock.alarms}
    summary=[]
    for k,series in sorted(history.items()):
        summary.append(dict(id=k,first=series[0]['frame'],last=series[-1]['frame'],
                            observations=len(series),nonempty=sum(r['area']>0 for r in series),cross=marks.get(k)))
    save_csv(folder/'road_tracks.csv',summary)
    save_csv(folder/'road_crossings.csv',clock.alarms,EVENTS)
    save_csv(folder/'road_observations.csv',obs)
    if video:
        from auto_render import encode
        from auto_detect import images
        from traffic_data import open_data,decode
        import cv2
        cv2.setNumThreads(1)
        with open_data(data,poses['seq'])as z:
            names=images(z,poses['seq'])
            frames=((decode(z.read(name),1),rec) for name,rec in zip(names,demo))
            info=dict(width=960,height=540,fps=25,line=270,frames=len(demo),uses_masks=True,source_offset=1,
                      credit='UA-DETRAC  /  '+names[0].split('/')[0].split('MVI_')[-1])
            encode(frames,info,video)
    print(poses['seq'],len(poses['tracks']),'帧，',len(obs),'次分割，',
          len(history),'个编号，',len(marks),'次质心首次越线。')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tracks',type=Path,default=RESULT/'records/tracks/flow/U26.json.gz')
    p.add_argument('--pixels',type=Path,default=RESULT/'records/pixels/U26.json.gz')
    p.add_argument('--output',type=Path,default=ROOT/'runs/road')
    p.add_argument('--data',type=Path,help='外部数据根目录，仅生成视频时使用')
    p.add_argument('--video',type=Path,help='在本机另存带编号的路口录像')
    a=p.parse_args()
    if a.video and not a.data:
        p.error('生成视频请指定 --data')
    export(a.tracks,a.pixels,a.output,a.data,a.video)
