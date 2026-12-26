"""[INPUT] Roboflow 交通片段、MobileSAM、首框及八组仅用于评分的近似轮廓。也可接收外部逐帧图像和首框。
[OUTPUT] outputs/robust 的轨迹、逐帧指标、计时、模拟遮挡和可视化。可按帧向独立评测器交付掩膜。
[POS] 在固定关键帧之间跟踪亚像素位置与尺度，按运动一致性接受重新分割。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from pathlib import Path
import time,csv,sys
import numpy as np
import cv2
import run_experiment as m
import adaptive as a

OUT=m.OUT_DIR/'robust'
OUT.mkdir(exist_ok=True)
# 固定遮挡区，坐标只用于制作输入。时间为原视频帧号，首尾都包含。
TESTS={'clean':None,'blocked':(199,207,403,356,427,440),
       'early':(186,194,419,326,443,410),'late':(206,214,392,375,416,459),
       'wide':(196,208,394,355,438,445),'after':(226,234,345,445,385,560),
       'texture':(201,213,391,361,428,464),'long':(216,235,345,412,389,559)}
def occlude(frames,case):
    if case=='clean':return frames
    begin,end,x0,y0,x1,y1=TESTS[case]
    data=[]
    for k,im in frames:
        if begin<=110+k<=end:
            im=im.copy()
            im[y0:y1,x0:x1]=128
            if case=='texture':
                y,x=np.indices((y1-y0,x1-x0))
                im[y0:y1,x0:x1]=(70+110*((x//9+y//10)%2))[:,:,None]
        data.append((k,im))
    return data

def save(key,rows):
    with (OUT/(key+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def area(mask):
    x,y,w,h=cv2.boundingRect(mask)
    M=cv2.moments(mask[y:y+h,x:x+w],binaryImage=True)
    return np.array([x+M['m10']/M['m00'],y+M['m01']/M['m00']]),(x,y,x+w,y+h),M['m00']

def motion(left,right,last,box,center,velocity):
    # 局部双向 LK。用反向误差、纹理误差和 RANSAC 删掉落在背景上的角点。
    h,w=last.shape
    x0,y0,x1,y1=box
    x,y=max(0,x0-26),max(0,y0-26)
    roi=np.s_[y:min(y1+26,h),x:min(x1+26,w)]
    crop=cv2.erode(last[roi],np.ones((3,3),np.uint8))
    p=cv2.goodFeaturesToTrack(left[roi],100,.012,3.,mask=crop,blockSize=3)
    if p is None or len(p)<4:return velocity,0
    lk=dict(winSize=(13,13),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,18,.015))
    q,ok,err=cv2.calcOpticalFlowPyrLK(left[roi],right[roi],p,None,**lk)
    b,back,_=cv2.calcOpticalFlowPyrLK(right[roi],left[roi],q,None,**lk)
    sel=(ok[:,0]>0)&(back[:,0]>0)&(err[:,0]<20)&(np.linalg.norm((p-b)[:,0],axis=1)<.8)
    if sel.sum()<4:return velocity,0
    basis=center-[x,y]
    u=(p[sel,0]-basis).astype('float32')
    v=(q[sel,0]-basis).astype('float32')
    M,hits=cv2.estimateAffinePartial2D(u,v,method=cv2.RANSAC,ransacReprojThreshold=1.25,maxIters=120)
    if M is None or hits.sum()<4:return velocity,0
    scale=np.linalg.norm(M[:,0])
    shift=M[:,2]
    if np.linalg.norm(shift-velocity[:2])>max(2.4,.65*np.linalg.norm(velocity[:2])):
        return velocity,0
    # 连续帧的车身不可能剧烈缩放。稀疏角点少时信任历史速率。
    ratio=min(1.,hits.sum()/15)
    s=np.clip(scale,.985,1.05)*ratio+velocity[2]*(1-ratio)
    return np.r_[shift,s],int(hits.sum())

def locate(image,template,pos,scale,bias):
    # 只在预测位置附近核对旧关键帧的外观。局部搜索容许车辆接近相机时放大。
    h,w=template.shape
    cx,cy=pos
    x=max(0,int(cx-w*scale));y=max(0,int(cy-h*scale))
    patch=image[y:int(cy+h*scale)+1,x:int(cx+w*scale)+1]
    best=-1.;answer=pos;size=scale
    for r in [.9,.95,1.,1.05,1.10,1.15]:
        z=r*scale
        if min(w*z,h*z)<.51 or round(w*z)>patch.shape[1] or round(h*z)>patch.shape[0]:continue
        match=cv2.resize(template,None,fx=z,fy=z,interpolation=cv2.INTER_LINEAR)
        if np.any(np.array(match.shape)>patch.shape):continue
        _,score,_,uv=cv2.minMaxLoc(cv2.matchTemplate(patch,match,cv2.TM_CCOEFF_NORMED))
        if score>best:
            best=score;answer=np.array(uv)+[x,y]+bias*z;size=z
    return best,answer,size

def forecast(rows,origin,scale):
    # 近似直线恒速接近相机时，成像宽度与深度成反比。用多段历史估算当前速率。
    size=rows[-1]['area']
    rates=[]
    for dt in range(8,min(17,len(rows))):
        old=rows[-1-dt]
        ratio=np.sqrt(size/old['area'])
        speed=(origin-[old['cx'],old['cy']])*ratio/dt
        rates.append(np.r_[speed,(ratio-1)/dt])
    ux,uy,q=np.median(rates,axis=0)
    def at(t):
        r=1./np.clip(1.-np.clip(q,-.01,.025)*t,.55,1.3)
        return origin+t*r*np.array([ux,uy]),scale*r
    return at

def track(p,frames,period=20,recover=True,perspective=False,initial=None,on_frame=None):
    history=[]; retry=False; wait=0; last_attempt=-20; good=0
    ahead=None
    rows=[];masks={};velocity=np.array([0.,0.,1.])
    for k,bgr in frames:
        begin=time.perf_counter()
        h,w=bgr.shape[:2]
        gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        n=0;agreement=-1.;similarity=-1.
        if k==0:
            prompt=m.INIT_BOX.copy() if initial is None else np.asarray(initial,dtype=np.float32).copy()
        else:
            delta,n=motion(prev,gray,last,box,center,velocity)
            # 当有效角点骤减时，局部遮挡物会主导 LK，保留遮挡前的运动和尺度。
            model=perspective and len(rows)>=12
            if recover and history and (n<.62*np.median(history) or (model and wait>0)):
                if model and not wait:
                    ahead=forecast(rows,pos.copy(),scale)
                delta=velocity.copy()
                n=0
                wait+=1; good=0
                retry=True
            else:
                if n:history=(history+[n])[-10:]
                wait=0;good+=1
            velocity=.66*velocity+.34*delta
            pos+=.86*delta[:2]+.14*velocity[:2]
            scale*=np.clip(.55*delta[2]+.45*velocity[2],.99,1.04)
            if model and ahead is not None and wait and wait<=24:
                pos,scale=ahead(wait)
                previous,_=ahead(wait-1)
                velocity[:2]=pos-previous
            if recover and (wait or retry or k%period==0):
                similarity,where,mag=locate(gray,template,pos,scale,bias)
                if similarity>.73 and (retry or wait):
                    pos=where;scale=mag
                    good=3;wait=0
            # 始终从上次接受的掩膜重采样，避免重复取整或插值。
            M=np.array([[scale,0,0],[0,scale,0]],np.float32)
            M[:,2]=pos-scale*anchor
            mask=cv2.warpAffine(key,M,(w,h),flags=cv2.INTER_NEAREST)
            if not cv2.countNonZero(mask):break  # 越出画面后不再输出，后续有标注帧由评测器计零
            center,box,size=area(mask)
            prompt=m.expand_box(box,.2,w,h)
            method='motion' if n else 'predict'
        if k==0 or (k%period==0 and not wait) or (retry and good>=3 and k-last_attempt>=5):
            retry=False;last_attempt=k
            p.set_image(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            choices,scores,_=p.predict(box=prompt[None,:],multimask_output=True)
            if k==0:
                pick=int(scores.argmax());accept=True
            else:
                overlap=np.array([np.count_nonzero(mask&v)/np.count_nonzero(mask|v) for v in choices])
                pick=int((overlap+.45*scores).argmax())
                agreement=overlap[pick]
                accept=agreement>=.67 and scores[pick]>=.70
                # 尺度与历史形状一致才能替换。被遮挡时不把背景加入原有车身。
                if recover:
                    ratio=np.count_nonzero(choices[pick])/size
                    accept=accept and .81<=ratio<=1.20 and (agreement>=.79 or similarity>.75)
            if accept:
                key=mask=choices[pick].astype(np.uint8)
                if not cv2.countNonZero(mask):break
                anchor,(x0,y0,x1,y1),_=area(mask)
                template=gray[y0:y1,x0:x1].copy();bias=anchor-[x0,y0]
                pos=anchor.copy();scale=1.
                method='sam'
            else:
                method='reject'
                if recover:retry=True
        center,box,size=area(mask)
        last,prev=mask,gray
        ms=(time.perf_counter()-begin)*1000
        rows.append(dict(clip=k,source=110+k,method=method,cx=center[0],cy=center[1],area=size,
                         inliers=n,scale=scale,agreement=agreement,similarity=similarity,ms=ms))
        if on_frame is not None:on_frame(k,mask,method)
        elif k in a.OUTLINES:masks[k]=mask.astype(bool)
    return rows,masks

def run(cases,methods,repeat=1):
    cv2.setNumThreads(2);m.torch.set_num_threads(4)
    frames,fps,n=m.load_sampled_frames(m.VIDEO_PATH,1)
    p=m.build_predictor();a.evaluate(p,frames[:3],'full')
    summary=[];scores=[]
    for case in cases:
        print('scenario',case,flush=True)
        data=occlude(frames,case)
        imgs={k:[] for k in a.OUTLINES}
        for tr in range(repeat if case=='clean' else 1):
            j=tr%len(methods)
            for mode in methods[j:]+methods[:j]:
                if mode.startswith(('new','fix')):
                    log,pred=track(p,data,int(mode[3:]),mode.startswith('fix'))
                elif mode=='perspective':
                    log,pred=track(p,data,14,True,True)
                else:log,pred=a.evaluate(p,data,mode)
                if not tr:
                    save(case+'_'+mode,log)
                    scores+=a.measure(data,case,mode,pred,imgs)
                ious=[v['iou'] for v in scores if v['test']==case and v['method']==mode]
                first=next((v['source'] for v in log if v['cy']>=400),None)
                line=dict(test=case,method=mode,trial=tr+1,calls=sum(v['method'] not in ('motion','predict','flow') for v in log),
                   rejects=sum(v['method']=='reject' for v in log),first=first,
                   ms=np.mean([r['ms'] for r in log]),iou=np.mean(ious),last_iou=ious[-1])
                summary.append(line);print(case,mode,first,'iou %.4f last %.3f ms %.3f'%(line['iou'],ious[-1],line['ms']),flush=True)
                save('summary',summary);save('iou',scores)
        table=np.vstack([np.hstack(imgs[k]) for k in (85,95,100,125)])
        cv2.imwrite(str(OUT/(case+'.png')),table)

if __name__=='__main__':
    if '--perspective' in sys.argv:
        OUT=m.OUT_DIR/'perspective'
        OUT.mkdir(exist_ok=True)
        # 新增两段较长遮挡。视频坐标用于生成输入，不参与运动外推。
        TESTS['center']=(193,212,374,333,451,456)
        TESTS['exit']=(220,237,313,412,398,579)
        run(TESTS,['fix14','perspective'])
    elif '--periods' in sys.argv:
        OUT=m.OUT_DIR/'intervals'
        OUT.mkdir(exist_ok=True)
        run(['clean','blocked'],['new20','new14','new10'])
        (m.OUT_DIR/'robust/intervals.csv').write_bytes((OUT/'summary.csv').read_bytes())
    else:
        run(TESTS,['periodic','adaptive','new14','fix14'],3)
