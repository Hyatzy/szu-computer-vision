"""[INPUT] 本地交通片段、MobileSAM、首框和独立描绘的八个多边形。
[OUTPUT] outputs/adaptive 内逐帧日志、越线敏感性、速度、轮廓、遮挡对照。
[POS] 对原有框跟踪加入基于位置的加密推理，仅用首帧与当时可见的信息。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from pathlib import Path
import csv, time
import numpy as np
import cv2
import run_experiment as m

OUT = m.OUT_DIR / "adaptive"
OUT.mkdir(exist_ok=True)
# 在未叠加预测的三倍放大视频帧上由 AI 按可见车身描边，排除投影。
# 帧号、裁剪原点、局部轮廓。仅用于测量，不给分割和光流算法。
OUTLINES = {
 75:(385,310,[(83,187),(83,147),(90,129),(74,128),(84,119),(93,122),(110,98),(133,94),(191,95),(209,119),(225,116),(231,121),(222,127),(226,151),(222,192),(92,194)]),
 85:(350,315,[(149,243),(147,191),(155,175),(140,170),(147,160),(159,161),(179,137),(197,133),(264,133),(275,137),(290,159),(303,155),(313,163),(300,168),(306,192),(299,241)]),
 90:(350,335,[(125,217),(123,167),(133,150),(117,144),(119,136),(138,133),(155,110),(188,102),(248,103),(260,108),(278,134),(291,128),(299,135),(284,143),(293,170),(286,220)]),
 95:(345,340,[(116,246),(115,190),(124,168),(106,164),(117,153),(131,158),(150,129),(172,124),(248,124),(260,130),(277,155),(288,149),(298,157),(283,164),(291,186),(285,246)]),
 100:(340,360,[(103,235),(100,180),(111,151),(92,145),(101,135),(117,140),(137,110),(166,103),(242,103),(254,108),(273,137),(286,130),(297,139),(283,145),(291,169),(284,234)]),
 105:(320,370,[(132,253),(130,196),(140,165),(121,162),(130,151),(146,155),(172,122),(198,116),(281,115),(293,121),(311,150),(328,145),(336,154),(324,161),(332,186),(323,255)]),
 115:(283,416,[(159,244),(158,176),(173,144),(152,137),(160,123),(177,129),(207,89),(243,81),(332,81),(347,86),(373,124),(387,117),(399,124),(388,137),(393,159),(383,244)]),
 125:(276,455,[(60,306),(56,226),(76,180),(52,174),(58,158),(80,161),(116,115),(151,106),(270,106),(284,111),(314,155),(331,150),(343,160),(333,170),(340,200),(321,305)])
}
def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def shift(old,new,mask):
    pts=cv2.goodFeaturesToTrack(old,mask=mask.astype('uint8')*255,maxCorners=60,
        qualityLevel=.05,minDistance=4,blockSize=5)
    if pts is None or len(pts)<3:
        return None
    dst,ok,_=cv2.calcOpticalFlowPyrLK(old,new,pts,None,winSize=(21,21),maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    use=ok.ravel()==1
    if use.sum()<3:
        return None
    dx,dy=np.median((dst-pts)[use,0,:],axis=0)
    return cv2.warpAffine(mask.astype('uint8'),np.float32([[1,0,dx],[0,1,dy]]),
                          (mask.shape[1],mask.shape[0]),flags=cv2.INTER_NEAREST)>0

def evaluate(predictor,frames,mode):
    box=m.INIT_BOX.copy()
    rows,examples=[],{}
    last=None
    for k,bgr in frames:
        h,w=bgr.shape[:2]
        start=time.perf_counter()
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        why='flow'
        if k==0 or mode=='full' or last is None or k%20==0:
            why='regular'
        else:
            mask=shift(before,gray,last)
            stat=m.mask_stats(mask) if mask is not None else None
            if stat is None or stat['area']<50:
                why='fallback'
            elif mode in ('adaptive','guarded') and abs(stat['centroid'][1]-m.LINE_Y)<=14:
                why='near'
        proposal=mask if why=='near' else None
        if why!='flow':
            predictor.set_image(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            masks,scores,_=predictor.predict(box=box[None,:],multimask_output=True)
            mask=masks[int(scores.argmax())]
            # 新分割与当前帧的光流预测不一致时，先沿用运动预测。
            if mode=='guarded' and proposal is not None:
                agree=(proposal&mask).sum()/(proposal|mask).sum()
                if agree<.6:
                    mask=proposal
                    why='reject'
        st=m.mask_stats(mask)
        if st is None or st['area']<50:
            last=None
            cx=cy=-1
        else:
            box=m.expand_box(st['bbox'],.25,w,h)
            last=mask
            cx,cy=st['centroid']
        before=gray
        ms=1000*(time.perf_counter()-start)
        rows.append(dict(clip=k,source=k+110,method=why,cx=cx,cy=cy,ms=ms,
                         state='lost' if cy<0 else 'after' if cy>=m.LINE_Y else 'before'))
        if k in OUTLINES:
            examples[k]=mask.copy()
    return rows,examples

def measure(frames,case,mode,masks,images):
    out=[]
    for k,(x,y,points) in OUTLINES.items():
        ref=np.zeros(masks[k].shape,np.uint8)
        pts=np.rint((np.array(points)+.5)/3-.5+[x,y]).astype(np.int32)
        cv2.fillPoly(ref,[pts],1)
        mask=masks[k]
        iou=(ref&mask).sum()/(ref|mask).sum()
        out.append(dict(test=case,method=mode,source=k+110,iou=iou))
        src=frames[k][1].copy()
        cv2.polylines(src,[pts],True,(0,210,255),1)
        boundaries,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(src,boundaries,-1,(203,255,5),1)
        images[k].append(src[y:y+120,x:x+140])
    return out

def main():
    import sys
    extra='--guard-only' in sys.argv
    m.torch.set_num_threads(4)
    frames,fps,n=m.load_sampled_frames(m.VIDEO_PATH,1)
    assert n==141 and fps==25
    p=m.build_predictor()
    evaluate(p,frames[:3],'full')
    stats=[];detail=[];events=[]
    if extra:
        def read(name):
            with (OUT/(name+'.csv')).open() as f:
                return [v for v in csv.DictReader(f) if v['method']!='guarded' and v['test']!='stride5']
        stats,detail,events=map(read,['summary','iou','events'])
    for case in ('clean','blocked'):
        data=frames
        if case=='blocked':
            data=[(i,img.copy() if 89<=i<=97 else img) for i,img in frames]
            for i in range(89,98):
                data[i][1][356:440,403:427]=128
        examples={k:[] for k in OUTLINES}
        methods=['guarded'] if extra else ['full','periodic','adaptive','guarded']
        for trial in range(3 if case=='clean' else 1):
            for mode in methods[trial:]+methods[:trial]:
                rows,masks=evaluate(p,data,mode)
                write(f'{case}_{mode}_{trial+1}',rows)
                if not trial:
                    detail+=measure(data,case,mode,masks,examples)
                    for line in range(395,406):
                        events.append(dict(test=case,method=mode,y=line,
                          first=next((r['source'] for r in rows if r['cy']>=line),None)))
                stats.append(dict(test=case,method=mode,trial=trial+1,
                    calls=sum(r['method']!='flow' for r in rows),
                    near=sum(r['method']in ('near','reject') for r in rows),
                    ms=np.mean([r['ms'] for r in rows]),
                    first=next((r['source'] for r in rows if r['cy']>=400),None),
                    iou=np.mean([v['iou'] for v in detail if v['test']==case and v['method']==mode])))
                print(stats[-1],flush=True)
                write('summary',stats)
                write('iou',detail)
                write('events',events)
            if not trial:
                table=np.vstack([np.hstack(examples[i]) for i in (90,95,100,125)])
                if extra:
                    table=np.hstack([cv2.imread(str(OUT/(case+'.png')))[:,:420],table])
                cv2.imwrite(str(OUT/(case+'.png')),table)
                cv2.imwrite(str(OUT/(case+'_95.png')),table[120:240])
    # 用原始每 5 帧输出复查阈值与抽样间隔，避免引入后验人工纠正。
    for key in ('0.25','flow'):
        with (m.OUT_DIR/'recheck'/f'{key}_1.csv').open() as f:
            rows=list(csv.DictReader(f))
        for line in range(395,406):
            events.append(dict(test='stride5',method=key,y=line,first=next(
                (q['source_frame'] for q in rows if float(q['cy'])>=line),None)))
    write('events',events)
if __name__=='__main__':
    main()
