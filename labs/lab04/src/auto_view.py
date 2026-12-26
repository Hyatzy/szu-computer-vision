"""[INPUT] 本地课程原片、整段自动跟踪记录、数值汇总和抽查图。
[OUTPUT] 内嵌逐帧图像、原始二值掩膜和评分记录的离线网页。
[POS] 只读取已落盘结果，不重新跟踪。模板与数据分离。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import cv2
from traffic_data import ROOT,table

DATA=ROOT/'outputs/auto'


def encode(blob):
    return 'data:image/jpeg;base64,'+base64.b64encode(blob).decode('ascii')


def bundle(base):
    clip=ROOT/'data/traffic_clip.mp4'
    obj=json.loads(gzip.decompress((base/'demo/video.json.gz').read_bytes()))
    info=obj['info']
    assert hashlib.sha256(clip.read_bytes()).hexdigest()==info['input_sha256']
    assert len(obj['frames'])==info['frames']
    v=cv2.VideoCapture(str(clip))
    images=[]
    for f in obj['frames']:
        ok,image=v.read()
        assert ok and image.shape[:2]==(info['height'],info['width'])
        assert [r['id'] for r in f['rows']]==[x[0] for x in f['masks']]
        ok,data=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,84,cv2.IMWRITE_JPEG_OPTIMIZE,1])
        assert ok
        images.append(encode(data.tobytes()))
    assert not v.read()[0]
    v.release()
    obj.update(images=images,events=table(base/'demo/crossings.csv'),
               summary=table(base/'summary.csv'),reference=table(base/'analysis/course.csv'))
    total=table(base/'analysis/overall.csv')
    discoveries=table(base/'analysis/discovery.csv')
    for row in total:
        records=[r for r in discoveries if r['split']!='dev' and r['method']==row['method']
                 and r['condition']=='all']
        assert len(records)==3 and sum(int(r['found']) for r in records)==int(row['found'])
        row.update(tinyrec=int(row['tiny_tp'])/int(row['tiny']),
                   perfect=sum(int(r['perfect']) for r in records),
                   switched=sum(int(r['switched']) for r in records))
    obj['overall']=total
    cases=json.loads((base/'figures/cases.json').read_text(encoding='utf8'))
    for row in cases:
        row['image']=encode((base/'figures'/row['file']).read_bytes())
    obj['cases']=cases
    return obj


def build(base,dest):
    code=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    packet=json.dumps(bundle(base),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert code.count('__RECORD__')==1
    doc=code.replace('__RECORD__',packet.replace('</','<\\/'))
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(doc,encoding='utf8')
    print(dest,len(doc.encode('utf8')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description='生成课程离线复核页')
    p.add_argument('--results',type=Path,default=DATA)
    p.add_argument('--output',type=Path,default=ROOT/'runs/lab04-auto.html')
    a=p.parse_args()
    build(a.results,a.output)
