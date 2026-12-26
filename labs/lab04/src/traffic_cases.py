"""[INPUT] 样例索引、原图、参考框及掩膜、逐帧预测与课堂工程。
[OUTPUT] 同一份视觉证据供离线交互页与报告作图使用。图像来自指定数据集。
[POS] 运行在选择方法和计分之后。按视频帧号及车辆编号定位，核对图像坐标。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import base64
import csv
import gzip
import json
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import cv2
import numpy as np
from traffic_data import open_data,files,decode
from traffic_metrics import BASE,read
from traffic_masks import unpack

BASELINE='perspective'
CANDIDATE='identity'


def raw_box(r,prefix):
    return np.array([float(r[prefix+k]) for k in 'xyuv'])


def contours(binary,offset,eps):
    paths,_ = cv2.findContours(binary.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    return [(cv2.approxPolyDP(c,eps,True).reshape(-1,2)+offset+.5).tolist()
            for c in paths if len(c)>=3 and cv2.contourArea(c)>1.0]


def rect(box):
    x,y,u,v = box
    if x==u or y==v:
        return []
    return [[[x,y],[u,y],[u,v],[x,v]]]


def crop_view(image,ref,road,context):
    # 随参考目标裁剪仅用于展示，所有评测均在原图坐标中完成。
    h,w = image.shape[:2]
    x,y,u,v = ref
    zoom = min(w/16.,h/9.,max(12.,(u-x)*context/16,(v-y)*context*.75/9))
    cw,ch = round(16*zoom),round(9*zoom)
    cx,cy = (u+x)*.5,(v+y)*.5
    left,top = int(np.clip(round(cx-cw/2),0,w-cw)),int(np.clip(round(cy-ch/2),0,h-ch))
    return (left,top,cw,ch)


def view(im,rold,rnew,label,mask_files,road,scale):
    ref = raw_box(rold,'g')
    x,y,w,h = crop_view(im,ref,road,scale)
    thumb = im[y:y+h,x:x+w]
    width = 704
    thumb = cv2.resize(thumb,(width,396),interpolation=cv2.INTER_AREA if w>width else cv2.INTER_CUBIC)
    ok,jpeg = cv2.imencode('.jpg',thumb,[cv2.IMWRITE_JPEG_QUALITY,89])
    assert ok
    frame,target = int(rold['frame']),int(rold['vehicle'])
    curves = []
    if road:
        curves = [rect(ref),rect(raw_box(rold,'p')),rect(raw_box(rnew,'p'))]
    else:
        curves.append(contours(label==target,(0,0),.5))
        for row,z in zip((rold,rnew),mask_files):
            b = tuple(raw_box(row,'p').astype(int))
            mask = unpack(z,target,frame,b)
            curves.append(contours(mask,b[:2],.5) if mask.any() else [])
    def coord(points):
        return [[round(704*(a-x)/w,2),round(396*(b-y)/h,2)] for a,b in points]
    outlines = [[coord(points) for points in curve] for curve in curves]
    return dict(frame=frame,photo=base64.b64encode(jpeg.tobytes()).decode('ascii'),
                old=round(float(rold['iou']),5),new=round(float(rnew['iou']),5),
                line=round(396*(270-y)/h,2) if road else None,curves=outlines,
                rival=int(rnew['rival']) if float(rnew['rival_iou'])>max(.5,float(rnew['iou'])) else None)


def overview(image,label,files,road,key,now,all_rows):
    """同一帧的目标来自同一批结果。只在绘图时合并，推理阶段不共享标注。"""
    h,w = image.shape[:2]
    ok,jpeg = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,85])
    assert ok
    by_method = [all_rows[name][key,now] for name in (BASELINE,CANDIDATE)]
    assert by_method[0].keys()==by_method[1].keys()
    vehicles = []
    for tid in sorted(by_method[0]):
        a,b = [t[tid] for t in by_method]
        if road:
            curves = [rect(raw_box(a,'g')),rect(raw_box(a,'p')),rect(raw_box(b,'p'))]
        else:
            curves = [contours(label==tid,(0,0),.55)]
            for row,z in zip((a,b),files):
                box = tuple(raw_box(row,'p').astype(int))
                mask = unpack(z,tid,now,box)
                curves.append(contours(mask,box[:2],.55) if mask.any() else [])
        assert curves[0]
        vehicles.append(dict(id=tid,curves=curves,box=raw_box(a,'g').tolist(),
                             scores=[float(a['iou']),float(b['iou'])],seed=int(a['seed'])))
    return dict(w=w,h=h,img=base64.b64encode(jpeg.tobytes()).decode('ascii'),vehicles=vehicles)


def examples(root,base,masks,requests):
    ids = {(r['seq'],r['vehicle']) for r in requests}
    selected = {(r['seq'],r['focus']) for r in requests}
    all_rows = {m:defaultdict(dict) for m in (BASELINE,CANDIDATE)}
    records = {}
    for name in (BASELINE,CANDIDATE):
        wanted = defaultdict(dict)
        with gzip.open(root/'frames'/(name+'.csv.gz'),'rt') as f:
            for r in csv.DictReader(f):
                index = r['seq'],int(r['vehicle'])
                at = r['seq'],int(r['frame'])
                if at in selected:
                    all_rows[name][at][index[1]] = r
                if index in ids:
                    wanted[index][int(r['frame'])] = r
        records[name] = wanted
    result = []
    with ZipFile(base/'instances.zip') as labels:
        for config in requests:
            key,vehicle = config['seq'],config['vehicle']
            road = key[0]=='U'
            old,new = (records[m][key,vehicle] for m in (BASELINE,CANDIDATE))
            assert old and old.keys()==new.keys()
            frames = sorted(old)
            focus = config['focus']
            assert focus in frames
            include = {int(round(i)) for i in np.linspace(frames[0],frames[-1],13)}
            include.update(focus+i for i in (-12,-6,-3,-1,0,1,3,6,12))
            include.update(config.get('show',[]))
            chosen = sorted(set(frames).intersection(include))
            photos = []
            panorama = None
            trace = [[f,round(float(old[f]['iou']),4),round(float(new[f]['iou']),4)] for f in frames]
            sources = [] if road else [ZipFile(masks/m/(key+'.zip')) for m in (BASELINE,CANDIDATE)]
            with open_data(base,key) as z:
                source,paths = files(z,key)
                for i in chosen:
                    picture = decode(z.read(paths[i-int(road)]),cv2.IMREAD_COLOR)
                    label = None if road else decode(labels.read(f'instances/{source}/{i:06d}.png'),-1)
                    if i==focus:
                        panorama = overview(picture,label,sources,road,key,i,all_rows)
                    photos.append(view(picture,old[i],new[i],label,sources,road,config.get('context',4.2)))
            for z in sources:
                z.close()
            assert panorama and any(v['id']==vehicle for v in panorama['vehicles'])
            result.append(dict(**config,trace=trace,photos=photos,overview=panorama))
    return result


def parse_number(value):
    if value=='':
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return round(float(value),6)
        except ValueError:
            return value


def build(root,save_to,samples,split):
    bundle = {}
    for f in ['summary','paired','lines','weather','occlusion','clear_summary','recoveries','videos','alignment']:
        rows = read(root/(f+'.csv'))
        bundle[f] = [{k:parse_number(v) if k!='source' else v for k,v in x.items()}
                     for x in rows if x['split']==split and
                     (f!='videos' or x['method'] in [BASELINE,CANDIDATE])]
    # 每条轨迹可核对两种方法的平均值、错跟和首次越线。无需浏览器解压外部表格。
    tracks = {}
    for x in read(root/'tracks.csv'):
        if x['split']!=split or x['method'] not in (BASELINE,CANDIDATE):
            continue
        item = tracks.setdefault((x['seq'],x['vehicle']),{k:parse_number(x[k]) for k in
                                  ['seq','vehicle','start','end','n','line_eligible','gt']})
        item['old' if x['method']==BASELINE else 'new'] = [parse_number(x[k]) for k in
                                                            ['iou','alarm','sustained','missing']]
    bundle['tracks'] = list(tracks.values())
    bundle['samples'] = samples
    bundle['split'] = split
    html = (Path(__file__).with_name('traffic_review.html')).read_text(encoding='utf-8')
    raw = json.dumps(bundle,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    assert html.count('/*DATA*/')==1
    save_to.write_text(html.replace('/*DATA*/',raw),encoding='utf-8')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=BASE)
    cli.add_argument('--data',type=Path,required=True)
    cli.add_argument('--cases',type=Path)
    cli.add_argument('--masks',type=Path)
    cli.add_argument('--split',choices=['dev','held'],default='held')
    cli.add_argument('--cache',type=Path)
    cli.add_argument('--html',type=Path)
    arg = cli.parse_args()
    requests = json.loads((arg.cases or arg.root/'cases.json').read_text(encoding='utf-8'))
    samples = examples(arg.root,arg.data,arg.masks or arg.root/'kitti_masks',requests)
    if arg.cache:
        arg.cache.write_text(json.dumps(samples,ensure_ascii=False),encoding='utf-8')
    if arg.html:
        build(arg.root,arg.html,samples,arg.split)
