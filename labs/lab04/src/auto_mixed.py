"""[INPUT] 仅 KITTI 0016 左相机整段 PNG。不读取标注或已生成轨迹。
[OUTPUT] 本地逐像素核对的无损录像，或自动视频入口输出的混合车流摘要。
[POS] 让同一段画面经过通用程序，验证两轮与四轮车辆可同时出现。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import hashlib
import subprocess
import cv2
from auto_detect import images,load
from traffic_data import open_data,decode,save_csv


def make_movie(data,target):
    target.parent.mkdir(exist_ok=True,parents=True)
    sums=[]
    with open_data(data,'K16') as z:
        paths=images(z,'K16')
        h,w=decode(z.read(paths[0]),1).shape[:2]
        cmd=['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24',
             '-s',f'{w}x{h}','-r','10','-i','pipe:0','-an','-c:v','ffv1','-threads','2',
             '-fflags','+bitexact','-flags:v','+bitexact','-pix_fmt','bgr0',str(target)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE)as child:
            for name in paths:
                raw=decode(z.read(name),1)
                sums.append(hashlib.sha256(raw.tobytes()).digest())
                child.stdin.write(raw.tobytes())
        if child.returncode!=0:
            raise RuntimeError('无损编码失败')
    cap=cv2.VideoCapture(str(target))
    for expected in sums:
        success,im=cap.read()
        assert success and hashlib.sha256(im.tobytes()).digest()==expected
    assert not cap.read()[0]
    cap.release()
    print('逐帧像素一致。',len(sums),'帧。')


def review(packet,target):
    pred=load(packet)
    assert pred['info']['frames']==209
    tags=defaultdict(list)
    both=0
    for t,frame in enumerate(pred['frames']):
        groups=set()
        for row in frame['rows']:
            k=row['class_id']
            groups.add(k in (1,3))
            tags[row['id']].append((t,row['name'],row['area']))
        both+=int(len(groups)>1)
    out=[]
    for ident,entries in sorted(tags.items()):
        hist=Counter(r[1] for r in entries)
        out.append(dict(id=ident,first=entries[0][0],last=entries[-1][0],frames=len(entries),
                        nonempty=sum(bool(s[2]) for s in entries),
                        **{k:hist[k] for k in ('bicycle','motorcycle','car','bus','truck')}))
    save_csv(target,out)
    print(both,'帧同时检出两轮与四轮车辆，',len(out),'个预测编号。')


if __name__=='__main__':
    p=argparse.ArgumentParser(description='生成 0016 无损录像或清点预测类别')
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--data',type=Path)
    group.add_argument('--records',type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.data:
        make_movie(a.data,a.output)
    else:
        review(a.records,a.output)
