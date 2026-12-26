"""[INPUT] 用户指定的视频或顺序图像和已保存的逐帧自动轨迹。
[OUTPUT] 16:9 无声 MP4，显示掩膜、编号、质心轨迹和首次越线。
[POS] 只绘制真实输出，不修改编号、补帧或校正越线时间。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from collections import defaultdict,deque
from functools import lru_cache
from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from auto_detect import load
from auto_segment import unpack

W,H=1920,1080
PALETTE=('#51edce','#ffab76','#8ec5ff','#ceacfd','#ff939e','#abd97c','#fad481','#49deff')
PAPER='#f4f8f8'
SUB='#a8c0c5'
GOLD='#ffdc69'
TEAL='#64e4c6'
BG='#0d1a22'
INK='#111f25'
RULE='#34505c'
NAMES={1:('自行车','Bike'),2:('汽车','Car'),3:('摩托车','Moto'),5:('客车','Bus'),7:('卡车','Truck')}
FONTS=('/System/Library/Fonts/Hiragino Sans GB.ttc','C:/Windows/Fonts/msyh.ttc',
       '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
FONT=next((p for p in FONTS if Path(p).exists()),None)


def tr(cn,en):
    return cn if FONT else en


@lru_cache(72)
def font(n,bold=False):
    if FONT:
        return ImageFont.truetype(FONT,n,index=1 if 'Hiragino' in FONT and bold else 0)
    try:
        return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf',n)
    except OSError:
        return ImageFont.load_default(size=n)


def col(idx):
    return PALETTE[(idx-1)%len(PALETTE)]


def rgb(s):
    return tuple(bytes.fromhex(s[1:]))


def intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


class Layout:
    def __init__(self,info):
        self.info=info
        self.alarms=[]
        self.history=defaultdict(lambda:deque(maxlen=42))
        self.born={}
        self.firstclass={}
        self.seen=set()
        self.scale=min(1408/info['width'],792/info['height'])
        self.width=round(info['width']*self.scale)
        self.height=round(info['height']*self.scale)
        self.x=44+(1408-self.width)//2
        self.y=140+(792-self.height)//2

    def paint(self,frame,f,t):
        info=self.info
        rows=f['rows']
        fmt=lambda idx:f'{idx:02d}'
        self.alarms.extend(f['alarms'])
        raw=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        for m in f['masks']:
            x,y,arr=unpack(m)
            if not arr.size:
                continue
            tile=raw[y:y+arr.shape[0],x:x+arr.shape[1]]
            active=arr.astype(bool)
            tile[active]=.56*tile[active]+.44*np.array(rgb(col(m[0])))
            curves,_=cv2.findContours(arr,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(tile,curves,-1,rgb(col(m[0])),1,cv2.LINE_AA)
        canvas=Image.new('RGB',(W,H),BG)
        view=Image.fromarray(cv2.resize(raw,(self.width,self.height),interpolation=cv2.INTER_LINEAR))
        d=ImageDraw.Draw(view)
        def xy(x,y):
            return round(x*self.scale),round(y*self.scale)
        def path(pts,c,thick=3):
            d.line(pts,INK,thick+2,joint='curve')
            d.line(pts,c,thick,joint='curve')
        def dot(x,y,n,c):
            d.ellipse((x-n,y-n,x+n,y+n),c,INK,2)
        ly=round(self.scale*info['line'])
        for start in range(0,self.width,32):
            path([(start,ly),(start+20,ly)],GOLD,4)
        labels=[]
        current=[]
        for r in rows:
            k=r['id']
            box=(*xy(r['x1'],r['y1']),*xy(r['x2'],r['y2']))
            self.born.setdefault(k,t)
            self.firstclass.setdefault(k,r['name'])
            c=col(k)
            d.rectangle(box,outline=c,width=2)
            if r['center_x'] is not None:
                a,b=xy(r['center_x'],r['center_y'])
                hist=self.history[k]
                if hist and t-hist[-1][0]>1:
                    hist.clear()
                hist.append((t,(a,b)))
                if len(hist)>1:
                    path([point for _,point in hist],c)
                dot(a,b,5,c)
            current.append((k,box))
        avoid=[b for k,b in current]
        for k,(x,y,a,b) in sorted(current,key=lambda item:(item[1][1],item[1][0])):
            label=fmt(k)
            dx=38 if len(label)==2 else 55
            dh=26
            choices=[(x,y-dh-3),(a-dx,y-dh-3),(a+5,y),(x-dx-5,y),(x,b+3),
                     (a+5,b),(x-dx-5,b),(x,y-2*dh-9)]
            def candidate(point):
                l,u=point
                l=max(1,min(l,self.width-dx-2))
                u=max(1,min(u,self.height-dh-2))
                rect=(l,u,l+dx,u+dh)
                score=6*sum(intersection(rect,z) for z in labels)+sum(intersection(rect,z) for z in avoid)
                return score,rect
            _,where=min(map(candidate,choices),key=lambda item:item[0])
            labels.append(where)
            d.rounded_rectangle(where,5,fill=col(k),outline=INK,width=1)
            d.text((where[0]+dx//2,where[1]+dh//2),label,font=font(17,True),anchor='mm',fill=INK)
        canvas.paste(view,(self.x,self.y))
        d=ImageDraw.Draw(canvas)
        def txt(x,y,string,size=24,color=PAPER,strong=False,anchor='lm'):
            d.text((x,y),str(string),font=font(size,strong),fill=color,anchor=anchor)
        def rule(y):
            d.line((1502,y,1874,y),RULE,2)
        d.rounded_rectangle((44,48,54,104),5,TEAL)
        txt(77,76,tr('全自动车辆跟踪','Vehicle tracking'),48,PAPER,True)
        txt(512,78,'YOLO26  +  MobileSAM' if info['uses_masks'] else 'YOLO26',28,TEAL)
        txt(1429,77,f"{t/info['fps']:05.2f} s",31,PAPER,True,'rm')
        if 'credit' in info:
            txt(1000,78,info['credit'],23,SUB)
        offset=info.get('source_offset',0)
        txt(1502,78,tr('原图帧号' if offset else '片段帧号','Frame'),24,SUB)
        txt(1874,76,f"{t+offset:03d} / {info['frames']-1+offset:03d}",31,PAPER,True,'rm')
        rule(141)
        txt(1503,191,tr('当前编号','Current IDs'),23,SUB)
        txt(1705,191,tr('越线次数','Crossings'),23,SUB)
        txt(1503,255,len(rows),60,TEAL,True)
        txt(1705,255,len(self.alarms),60,GOLD,True)
        rule(320)
        txt(1503,370,tr('最近出现的编号','Recently seen'),27,PAPER,True)
        latest=sorted(rows,key=lambda r:(-self.born[r['id']],r['id']))[:5]
        for j,r in enumerate(latest):
            line=429+j*53
            k=r['id']
            d.rounded_rectangle((1504,line-16,1564,line+16),5,col(k))
            txt(1534,line,fmt(k),21,INK,True,'mm')
            txt(1586,line,tr(*NAMES[r['class_id']]),23,PAPER)
            txt(1873,line,tr('新出现','New') if t-self.born[k]<12 else f"{r['confidence']:.0%}",22,SUB,False,'rm')
        rule(694)
        txt(1503,745,tr('首次越线','First crossing'),27,PAPER,True)
        if not self.alarms:
            txt(1503,817,tr('尚无车辆越线','No event yet'),24,SUB)
        for j,r in enumerate(reversed(self.alarms[-3:])):
            ly=801+j*51
            k=r['id']
            txt(1503,ly,'#'+fmt(k),24,col(k),True)
            text=tr('向下','Down') if r['direction']=='down' else tr('向上','Up')
            txt(1586,ly,text,23,PAPER)
            txt(1874,ly,tr(f"第 {r['frame']+offset} 帧",f"F {r['frame']+offset}"),22,GOLD,False,'rm')
        d.rounded_rectangle((44,963,1876,970),3,RULE)
        d.rounded_rectangle((44,963,44+int(1832*(t+1)/info['frames']),970),3,TEAL)
        note=tr('以编号区分车辆，圆点标出掩膜质心。','Dots show the centroid of each numbered vehicle.')
        if info.get('identities',99)<=len(PALETTE):
            note=tr('不同颜色对应不同编号，圆点标出掩膜质心。','Colours indicate IDs. Dots mark mask centroids.')
        txt(44,1017,note
              if info['uses_masks'] else tr('圆点标出检测框中心。','Dots mark box centres.'),23,SUB)
        txt(1876,1017,tr('黄虚线为越线位置，每个编号只计一次。','Yellow line. One event per ID.'),23,SUB,False,'rm')
        return np.asarray(canvas)


def render(video,records,output,stills=()):
    from auto_video import hash_file
    packet=load(records)
    info=packet['info']
    assert hash_file(video)==info['input_sha256'] and len(packet['frames'])==info['frames']
    cap=cv2.VideoCapture(str(video))
    def sequence():
        for t,record in enumerate(packet['frames']):
            ok,image=cap.read()
            if not ok:
                raise RuntimeError(f'源视频未读到第 {t} 帧')
            yield image,record
    try:
        encode(sequence(),info,output,stills)
    finally:
        cap.release()


def encode(stream,info,output,stills=()):
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    layout=Layout(info)
    proc=None
    writer=None
    if shutil.which('ffmpeg'):
        cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-s',f'{W}x{H}','-pix_fmt','rgb24',
             '-r',str(info['fps']),'-i','pipe:0','-an','-c:v','libx264','-threads','2',
             '-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    else:
        writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),info['fps'],(W,H))
        if not writer.isOpened():
            raise RuntimeError('视频编码不可用，请安装 FFmpeg 或使用 --no-video')
    try:
        count=0
        for t,(bgr,f) in enumerate(stream):
            count+=1
            canvas=layout.paint(bgr,f,t)
            if t in stills:
                Image.fromarray(canvas).save(output.with_name(f'frame-{t:04d}.png'))
            if proc:
                proc.stdin.write(canvas.tobytes())
            else:
                writer.write(cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
        if count!=info['frames']:
            raise RuntimeError('视频解码帧数和轨迹数不同')
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError('FFmpeg 编码失败')
        if writer:
            writer.release()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('source','records','output'):
        ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--stills',type=int,nargs='+',default=[])
    args=ap.parse_args()
    render(args.source,args.records,args.output,args.stills)
