"""[INPUT] 已归档的自动候选、轨迹、车身掩膜、评分缓存与视频原图。
[OUTPUT] 课程报告和离线复核页使用的六张对照图及每张的源帧说明。
[POS] 取例在推理完成之后。可视化只标注观察结果，不参与模型选型或计分。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from PIL import Image,ImageDraw
from auto_detect import images,load
from auto_segment import unpack
from auto_render import font,tr
from traffic_data import ROOT,open_data,decode,table

BASE=ROOT/'outputs/auto'
INK='#122e37'
GREEN='#00e9cc'
YELLOW='#ffd35b'
ORANGE='#df5839'
DARKGREEN='#006e64'
PAPER='#ffffff'
GAP=24
PW=864
PH=424


def color(code):
    return tuple(bytes.fromhex(code[1:]))


def title(d,x,y,label,n=33,c=INK,anchor='lm',bold=True):
    d.text((x,y),label,font=font(n,bold),anchor=anchor,fill=c)


def picture(data,key,t):
    with open_data(data,key) as z:
        return cv2.cvtColor(decode(z.read(images(z,key)[t]),1),cv2.COLOR_BGR2RGB)


def box(panel,r,c=GREEN,n=5):
    draw=ImageDraw.Draw(panel)
    draw.rectangle(r,outline='#132828',width=n+2)
    draw.rectangle(r,outline=c,width=n)


def dash(d,y):
    for i in range(0,PW,37):
        d.line((i,y,i+22,y),INK,8)
        d.line((i,y,i+22,y),YELLOW,5)


def dot(d,x,y,c):
    d.ellipse((x-9,y-9,x+9,y+9),c,INK,3)


def frame(im,crop):
    x,y,w,h=crop
    assert 0<=x<x+w<=im.shape[1] and 0<=y<y+h<=im.shape[0]
    cut=Image.fromarray(im[y:y+h,x:x+w]).resize((PW,PH),Image.Resampling.LANCZOS)
    def point(a,b):
        return round((a-x)*PW/w),round((b-y)*PH/h)
    def bounds(r):
        return (*point(r[1],r[2]),*point(r[3],r[4]))
    return cut,point,bounds


def overlay(image,packed,alpha=.44):
    x,y,m=unpack(packed)
    if m.size:
        view=image[y:y+len(m),x:x+m.shape[1]]
        view[m>0]=(1-alpha)*view[m>0]+alpha*np.array(color(GREEN))


def outline(image,mask,c,thickness=4):
    a=np.array(image)
    curves,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(a,curves,-1,color(INK),thickness+2,cv2.LINE_AA)
    cv2.drawContours(a,curves,-1,color(c),thickness,cv2.LINE_AA)
    return Image.fromarray(a)


def panel(pic,left,right,accent=DARKGREEN):
    holder=Image.new('RGB',(PW,PH+68),PAPER)
    holder.paste(pic,(0,68))
    d=ImageDraw.Draw(holder)
    title(d,1,33,left,34)
    title(d,PW-3,33,right,31,accent,'rm',False)
    return holder


def grid(panels,columns=2):
    w,h=panels[0].size
    assert len(panels)%columns==0
    rows=len(panels)//columns
    result=Image.new('RGB',(columns*(w+GAP)-GAP,rows*(h+GAP)-GAP),PAPER)
    for j,p in enumerate(panels):
        result.paste(p,((j%columns)*(w+GAP),(j//columns)*(h+GAP)))
    return result


def save(image,folder,name):
    folder.mkdir(exist_ok=True,parents=True)
    image.save(folder/(name+'.jpg'),quality=94,subsampling=0,optimize=True)


def course(view,out):
    demo=load(view/'demo/video.json.gz')
    packets=demo['frames']
    cap=cv2.VideoCapture(str(ROOT/'data/traffic_clip.mp4'))
    pics={}
    for t in range(len(packets)):
        ok,bgr=cap.read()
        assert ok
        if t in (0,93,94,140):
            pics[t]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    cap.release()
    result=[]
    for t,im in pics.items():
        rows=packets[t]['rows']
        for m in packets[t]['masks']:
            if t==0 or m[0]==3:
                overlay(im,m)
        cut={0:(383,137,520,255),93:(316,358,184,90),94:(316,358,184,90),140:(77,553,330,162)}[t]
        pic,point,rect=frame(im,cut)
        d=ImageDraw.Draw(pic)
        if t in (93,94):
            dash(d,point(0,400)[1])
        for r in rows:
            k=r['id']
            if t and k!=3:
                continue
            a=rect((0,r['x1'],r['y1'],r['x2'],r['y2']))
            if t==0:
                x,y,u,v=a
                box(pic,a,GREEN,4)
                xx,yy={1:(u+3,y),2:(u+3,y),3:(x-61,y),4:(u+3,y),5:(x-61,y)}[k]
                d.rounded_rectangle((xx,yy,xx+56,yy+40),5,INK)
                title(d,xx+28,yy+19,f'{k:02}',29,PAPER,'mm')
            if k==3:
                dot(d,*point(r['center_x'],r['center_y']),YELLOW if t==0 else GREEN)
        car,=[r for r in rows if r['id']==3]
        tag=tr('5 个自动编号','5 automatic IDs') if t==0 else ('03      y = %.2f'%car['center_y'])
        result.append(panel(pic,tr(f'原片第 {t+110} 帧',f'Frame {t+110}'),tag))
    save(grid([result[i] for i in [0,3,1,2]]),out,'course')


def road(data,view,out):
    key='U26'
    trk=load(view/'records/tracks/flow/U26.json.gz')['tracks']
    masks=load(view/'records/pixels/U26.json.gz')['frames']
    info=table(view/'analysis/road_tracks.csv')
    row,=[r for r in info if r['id']=='20']
    assert int(row['first'])==51 and int(row['observations'])==149
    sequence=[r for r in table(view/'analysis/road_observations.csv') if r['id']=='20']
    result=[]
    for t in (48,51,61,83):
        im=picture(data,key,t)
        target=next((r for r in trk[t] if r[0]==20),None)
        cut=(512,132,448,220) if t!=83 else (296,85,448,220)
        if target:
            m,=[m for m in masks[t] if m[0]==20]
            overlay(im,m,.37)
        pic,point,rect=frame(im,cut)
        d=ImageDraw.Draw(pic)
        dash(d,point(0,270)[1])
        if target:
            box(pic,rect(target))
            line=[point(float(r['center_x']),float(r['center_y'])) for r in sequence
                  if int(r['frame'])<=t and r['center_x']]
            if len(line)>1:
                d.line(line,INK,10)
                d.line(line,GREEN,5)
            dot(d,*line[-1],GREEN)
        desc={48:tr('尚未入画','Before entry'),51:tr('分配 20 号','New ID 20'),
              61:tr('20 号框中心越线','ID 20 crosses'),83:tr('仍为 20 号','Still ID 20')}[t]
        result.append(panel(pic,'MVI_40161   /   '+tr(f'第 {t+1} 帧',f'F {t+1}'),desc))
    save(grid(result),out,'newcar')



def mixed(data,view,out):
    result=[]
    frames=load(view/'mixed/video.json.gz')['frames']
    for t,crop,number in [(162,(486,72,546,268),5),(178,(746,108,478,235),21)]:
        im=picture(data,'K16',t)
        for idx,edge in [(13,GREEN),(number,YELLOW)]:
            m,=[m for m in frames[t]['masks'] if m[0]==idx]
            x,y,mask=unpack(m)
            view0=im[y:y+len(mask),x:x+mask.shape[1]]
            view0[mask>0]=.59*view0[mask>0]+.41*np.array(color(edge))
        pic,_,bounds=frame(im,crop)
        for idx,edge in [(13,GREEN),(number,YELLOW)]:
            r,=[r for r in frames[t]['rows'] if r['id']==idx]
            assert r['class_id']==(1 if idx==13 else 2)
            x,y,u,v=bounds((0,r['x1'],r['y1'],r['x2'],r['y2']))
            box(pic,(x,y,u,v),edge,4)
            d=ImageDraw.Draw(pic)
            a,b=(x,v+3) if idx==13 else (u-58,y-43)
            d.rounded_rectangle((a,b,a+58,b+38),5,INK)
            title(d,a+29,b+18,f'{idx:02}',29,edge,'mm')
        result.append(panel(pic,'0016   /   '+tr(f'第 {t} 帧',f'F{t}'),
                            tr(f'自行车 13   汽车 {number:02}',f'Bicycle 13   Car {number:02}')))
    save(grid(result),out,'mixed')


def parked(data,view,matches,out):
    key='K16'
    pair=[load(matches/(m+'.json.gz'))[key] for m in ('flow','memory')]
    trace=[]
    for row in pair:
        trace.append([next((j for i,j,s in f['pairs'] if i==1002),None) for f in row['audit']])
    positions=load(view/'records/tracks/flow/K16.json.gz')['tracks']
    result=[]
    for t in (12,29,36,195):
        a,b=trace[0][t],trace[1][t]
        im=picture(data,key,t)
        pic,point,rect=frame(im,(822,107,394,193))
        if a is not None:
            r,=[r for r in positions[t] if r[0]==a]
            box(pic,rect(r))
        label=tr('未匹配','Not matched') if a is None else tr(f'原 {a:02d}    恢复后 {b:02d}',f'Base {a:02d}   New {b:02d}')
        result.append(panel(pic,tr(f'第 {t} 帧',f'Frame {t}'),label,DARKGREEN if b else ORANGE))
    pics=grid(result)
    w,h=pics.size
    board=Image.new('RGB',(w,h+204),PAPER)
    board.paste(pics)
    d=ImageDraw.Draw(board)
    left=245
    for j,v in enumerate(trace):
        y=h+54+j*62
        title(d,1,y,[tr('默认编号','Original ID'),tr('恢复后编号','Restored ID')][j],32)
        for i,value in enumerate(v):
            a=left+round((w-left)*i/len(v))
            b=left+round((w-left)*(i+1)/len(v))
            fill=('#d8dfde' if value is None else DARKGREEN if value==2 else '#e37746')
            d.rectangle((a,y-17,b,y+17),fill)
    for i in (0,50,100,150,208):
        title(d,left+round((w-left)*i/209),h+173,str(i),28,INK,'rm' if i==208 else 'mm',False)
    save(board,out,'parked')


def mask_pair(data,truth,view,out):
    result=[]
    for key,t,ref_id,number,crop in [
        ('K02',112,1002,23,(30,135,340,167)),
        ('K06',14,1001,3,(865,135,219,108))]:
        im=picture(data,key,t)
        with ZipFile(data/'instances.zip') as z:
            b=z.read(f'instances/{int(key[1:]):04}/{t:06d}.png')
            truthmap=(decode(b,-1)==ref_id).astype(np.uint8)
        assert any(r[0]==ref_id for r in load(truth/(key+'.json.gz'))['labels'][t])
        maskrow,=[m for m in load(view/'records/pixels'/(key+'.json.gz'))['frames'][t] if m[0]==number]
        r,=[r for r in load(view/'records/tracks/flow'/(key+'.json.gz'))['tracks'][t] if r[0]==number]
        x,y,cut=unpack(maskrow)
        pred=np.zeros_like(truthmap)
        pred[y:y+len(cut),x:x+cut.shape[1]]=cut
        def local(mask):
            x,y,w,h=crop
            return cv2.resize(mask[y:y+h,x:x+w],(PW,PH),interpolation=cv2.INTER_NEAREST)
        def iou(mask):
            return (mask&truthmap).sum()/(mask|truthmap).sum()
        rect=np.zeros_like(pred)
        a,b,u,v=map(round,r[1:5])
        rect[b:v,a:u]=1
        raw,_,_=frame(im,crop)
        label=f'{int(key[1:]):04}  /  F{t}'
        for is_mask,m in enumerate((rect,pred)):
            marked=outline(outline(raw,local(truthmap),YELLOW,7),local(m),GREEN,4)
            result.append(panel(marked,label,(tr('掩膜','Mask') if is_mask else tr('整框','Box'))+f'   IoU {iou(m):.3f}'))
        print(key,t,ref_id,number,'box',round(iou(rect),4),'mask',round(iou(pred),4))
    save(grid(result),out,'masks')


def missed(data,truth,view,out):
    results=[]
    for key,t,ident,crop,label in [
        ('U28',80,43,(140,0,352,173),'MVI_40171   /   F81'),
        ('K01',70,1027,(949,103,260,128),'0001   /   F70'),
        ('K20',463,1108,(0,126,350,172),'0020   /   F463'),
        ('K17',70,None,(0,32,680,334),'0017   /   F70')]:
        pic,_,rect=frame(picture(data,key,t),crop)
        if ident is not None:
            row,=[r for r in load(truth/(key+'.json.gz'))['labels'][t] if r[0]==ident]
            box(pic,rect(row),YELLOW)
            note=tr(f'参考 {ident}',f'GT {ident}')
        else:
            row,=load(view/'records/tracks/flow/K17.json.gz')['tracks'][t]
            box(pic,rect(row),GREEN)
            note=tr('无对应标注','No label')
        results.append(panel(pic,label,note,ORANGE if ident else DARKGREEN))
    save(grid(results),out,'missed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description='从真实保存的结果重建案例图。')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--truth',type=Path,required=True)
    p.add_argument('--results',type=Path,default=BASE)
    p.add_argument('--output',type=Path,default=ROOT/'runs/figures')
    a=p.parse_args()
    course(a.results,a.output)
    road(a.data,a.results,a.output)
    mixed(a.data,a.results,a.output)
    parked(a.data,a.results,a.results/'matches',a.output)
    mask_pair(a.data,a.truth,a.results,a.output)
    missed(a.data,a.truth,a.results,a.output)
