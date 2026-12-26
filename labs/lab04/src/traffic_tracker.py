"""[INPUT] 单辆车的提示框、按时间顺序送入的 BGR 帧、MobileSAM、输出回调。
[OUTPUT] 每帧一个预测掩膜与更新动作。离开画面后停止输出。
[POS] 跟踪器仅使用已经到达的图像，不接收数据集名称、终止时刻或后续标注。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import cv2
import numpy as np

KERNEL = np.ones((3,3),np.uint8)
LK = dict(winSize=(19,19), maxLevel=3, criteria=(3,22,.015))


def box_of(mask):
    x,y,w,h = cv2.boundingRect(mask)
    return np.array([x,y,x+w,y+h],dtype=np.float64)


def center(box):
    return (box[:2]+box[2:])*.5


def clip_box(box, shape):
    h,w = shape
    return np.clip(box,0,[w,h,w,h])


def measure(before, now, mask, bb, velocity, k):
    """掩膜内角点双向核对。在随车移动的局部坐标中估计平移和缩放。"""
    x,y,u,v = bb.astype(int)
    h,w = mask.shape
    pad = min(116,max(39,round(.55*max(u-x,v-y))))
    l,t,r,b = max(0,x-pad),max(0,y-pad),min(w,u+pad),min(h,v+pad)
    prev = before[t:b,l:r]
    valid = cv2.erode(mask[t:b,l:r],KERNEL,iterations=max(1,min(5,min(u-x,v-y)//32)))
    src = cv2.goodFeaturesToTrack(prev,110,.008,max(2.,min(u-x,v-y)/24),mask=valid,blockSize=3)
    if src is None or len(src)<3:
        return velocity.copy(), 0
    # 以最近的平移作为搜索起点，初始帧允许迅速进入视野的目标。
    guess = src+velocity[:2].astype(np.float32)
    curr = now[t:b,l:r]
    dst,ok,err = cv2.calcOpticalFlowPyrLK(prev,curr,src,guess,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**LK)
    rev,back,_ = cv2.calcOpticalFlowPyrLK(curr,prev,dst,src.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**LK)
    good = ((ok[:,0]>0)&(back[:,0]>0)&(err[:,0]<30)&
            (np.linalg.norm((src-rev)[:,0],axis=1)<1.35))
    if good.sum()<3:
        return velocity.copy(), 0
    bias = (center(bb)-[l,t]).astype(np.float32)
    a,b = src[good,0]-bias,dst[good,0]-bias
    M,hit = cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.65,maxIters=110)
    if M is None or hit.sum()<3:
        return velocity.copy(), 0
    n = int(hit.sum())
    delta = M[:,2]
    speed = np.linalg.norm(velocity[:2])
    length = max(u-x,v-y)
    if k>2 and np.linalg.norm(delta-velocity[:2])>max(4,.12*length,.85*speed):
        return velocity.copy(), 0
    scale = np.linalg.norm(M[:,0])
    alpha = min(1.,n/10.) if .86<scale<1.18 else 0.
    s = alpha*scale+(1-alpha)*velocity[2]
    return np.array([*delta,np.clip(s,.90,1.15)]),n


class Shape:
    """保留上次确认的非空掩膜。光流在浮点坐标中累计，每帧只栅格化一次。"""
    def __init__(self, mask):
        self.mask = mask
        self.box = box_of(mask)
        self.origin = center(self.box)
        self.pos = self.origin.copy()
        self.mag = 1.

    def move(self, delta):
        self.pos += delta[:2]
        self.mag *= delta[2]
        dx,dy = self.pos-self.mag*self.origin
        mat = np.array([[self.mag,0,dx],[0,self.mag,dy]], np.float32)
        h,w = self.mask.shape
        return cv2.warpAffine(self.mask,mat,(w,h),flags=cv2.INTER_NEAREST)


def segment(p, bgr, box, mask=None):
    p.set_image(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    choices,scores,_ = p.predict(box=np.asarray(box,dtype=np.float32)[None,:],multimask_output=True)
    if mask is None:
        return choices[int(scores.argmax())].astype(np.uint8),'sam'
    size = cv2.countNonZero(mask)
    # 缩小比较区域。掩膜面积仍取整张图，避免误选延伸到相邻车辆的分割。
    x,y,u,v = box_of(mask).astype(int)
    inter = np.count_nonzero(choices[:,y:v,x:u] & mask[y:v,x:u],axis=(1,2))
    areas = np.count_nonzero(choices,axis=(1,2))
    iou = inter/(size+areas-inter)
    chosen = int((iou+.65*scores).argmax())
    if iou[chosen]>=.45 and scores[chosen]>=.54 and .55<=areas[chosen]/size<=1.8:
        return choices[chosen].astype(np.uint8),'sam'
    return mask,'reject'


def track(p, frames, initial, emit, method):
    if method in ("identity","no_detector","guard","guard7","guided","dense","zoom","visual"):
        return follow(p,frames,initial,emit,method)
    periods = {'flow':0,'refresh':7}
    period = periods[method]
    velocity = np.array([0.,0.,1.])
    for k,bgr in frames:
        gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        if k == 0:
            mask,action = segment(p,bgr,initial)
        else:
            delta,n = measure(previous,gray,mask,box,velocity,k)
            if n:
                velocity = delta if k==1 else .50*velocity+.50*delta
            elif k>1:
                velocity[2] = 1.+.96*(velocity[2]-1.)
            mask = state.move(delta)
            action = 'flow' if n else 'coast'
            if period and k%period==0 and cv2.countNonZero(mask):
                bb = box_of(mask)
                dx,dy = (bb[2:]-bb[:2])*.06
                prompt = clip_box(bb+[-dx,-dy,dx,dy],gray.shape)
                mask,action = segment(p,bgr,prompt,mask)
        if not cv2.countNonZero(mask):
            break
        if action == 'sam':
            state = Shape(mask)
        box = box_of(mask)
        previous = gray
        emit(k,mask,action)


def match_detection(candidates, box):
    if not len(candidates):
        return box, 0.
    wh = np.maximum(box[2:]-box[:2],1.)
    size = np.maximum(candidates[:,2:4]-candidates[:,:2],1.)
    inter = np.maximum(0., np.minimum(candidates[:,2:4],box[2:])-
                       np.maximum(candidates[:,:2],box[:2])).prod(axis=1)
    overlap = inter/(np.prod(wh)+size.prod(axis=1)-inter)
    offset = ((candidates[:,:2]+candidates[:,2:4])*.5-center(box))/wh
    distance = np.linalg.norm(offset,axis=1)
    conf = candidates[:,4]
    rank = overlap+.18*conf-.22*distance
    j = int(rank.argmax())
    if overlap[j]<.24 or distance[j]>.57 or rank[j]<.28:
        return box,0.
    return candidates[j,:4],conf[j]


def template_step(prev,gray,box,velocity):
    """当车身角点不足时，在预测点附近核对上一帧的灰度块。"""
    x,y,u,v = box.astype(int)
    w,h = u-x,v-y
    if min(w,h)<6:
        return velocity.copy()
    px,py = np.rint(velocity[:2]).astype(int)
    pad = int(min(45,max(12,.43*max(w,h))))
    a,b = max(x+px-pad,0),max(y+py-pad,0)
    patch = gray[b:v+py+pad,a:u+px+pad]
    template = prev[y:v,x:u]
    if patch.shape[0]<h or patch.shape[1]<w or template.std()<3:
        return velocity.copy()
    _,peak,_,ij = cv2.minMaxLoc(cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED))
    if peak<.64:
        return velocity.copy()
    move = np.array([ij[0]+a-x,ij[1]+b-y],dtype=float)
    blend = min(1.,(peak-.60)*3.5)
    return np.r_[move*blend+velocity[:2]*(1.-blend),velocity[2]]


def stretch(key, basis, target):
    scale = (target[2:]-target[:2])/np.maximum(1.,basis[2:]-basis[:2])
    dx,dy = target[:2]-scale*basis[:2]
    mat = np.array([[scale[0],0,dx],[0,scale[1],dy]],np.float32)
    h,w = key.shape
    return cv2.warpAffine(key,mat,(w,h),flags=cv2.INTER_NEAREST)


def renew(p,bgr,bb,mask,zoom):
    """用当前投影约束新的分割。局部放大时将结果粘回原图坐标。"""
    height,width = mask.shape
    x,y,u,v = clip_box(bb,mask.shape)
    edge = max(u-x,v-y)
    if zoom and edge<260:
        side = int(round(max(176,edge*3.0)))
        l,t = max(0,round((x+u-side)/2)),max(0,round((y+v-side)/2))
        r,b = min(l+side,width),min(t+side,height)
        l,t = max(0,r-side),max(0,b-side)
        p.set_region(cv2.cvtColor(bgr[t:b,l:r],cv2.COLOR_BGR2RGB))
    else:
        l,t,r,b = 0,0,width,height
        p.set_image(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    d = .025*edge
    prompt = clip_box(np.array([x-l-d,y-t-d,u-l+d,v-t+d]),(b-t,r-l))
    preds,scores,_ = p.predict(box=prompt[None,:].astype(np.float32),multimask_output=True)
    area = cv2.countNonZero(mask)
    ix,iy,iu,iv = box_of(mask).astype(int)
    left,top,right,bot = max(l,ix),max(t,iy),min(r,iu),min(b,iv)
    if left>=right or top>=bot:
        return mask,'reject'
    inter = np.count_nonzero(preds[:,top-t:bot-t,left-l:right-l]&mask[top:bot,left:right],axis=(1,2))
    sizes = np.count_nonzero(preds,axis=(1,2))
    agreement = inter/(area+sizes-inter)
    j = int((.68*agreement+scores).argmax())
    if agreement[j]<.39 or scores[j]<.54 or not .45<=sizes[j]/area<=1.96:
        return mask,'reject'
    output = np.zeros_like(mask)
    output[t:b,l:r] = preds[j]
    return output,'sam'


def follow(p,frames,initial,emit,method):
    strict = method in ('identity','no_detector')
    advanced = method.startswith('guard') or strict
    period = {'identity':7,'no_detector':7,'guard':7,'guard7':7,'guided':7,'dense':3,'zoom':6,'visual':7}[method]
    velocity = np.array([0.,0.,1.])
    for k,bgr in frames:
        gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        if k == 0:
            mask,action = segment(p,bgr,initial)
            if not cv2.countNonZero(mask):
                break
            key = mask
            base = box_of(mask)
            box = np.array(initial,dtype=float)
            last = base
            still = 0
            ref = box.copy()
            last_refresh = 0
        else:
            prior = velocity.copy()
            if advanced and k==1:
                from traffic_camera import camera_at
                move = camera_at(p.camera(),center(box))
                if np.linalg.norm(move)>.20*max(box[2:]-box[:2]):
                    prior[:2] = move
            delta,n = measure(previous,gray,mask,last,prior,k)
            if n < 3:
                delta = template_step(previous,gray,last,prior)
            if advanced and k==1 and np.linalg.norm(prior[:2])>18 and np.linalg.norm(delta[:2])<.35*np.linalg.norm(prior[:2]):
                delta = prior
            if strict and k>2 and np.linalg.norm(velocity[:2])>2.4:
                # 减少单帧光流误差对运动方向的影响。
                delta[:2] = .72*delta[:2]+.28*velocity[:2]
            if advanced and np.linalg.norm(delta[:2])<.8 and abs(delta[2]-1)<.045:
                still += 1
            else:
                still = max(0,still-2)
            stable = advanced and still>=3
            motion = center(box)+delta[:2]
            half = (box[2:]-box[:2])*.5*delta[2]
            target = np.r_[motion-half,motion+half]
            visible = clip_box(target,gray.shape)
            if min(visible[2:]-visible[:2])<2:
                break
            cand,conf = match_detection(p.candidates(),visible) if method not in ('visual','no_detector') else (visible,0.)
            if advanced and conf:
                ratio = (cand[2:]-cand[:2])/np.maximum(visible[2:]-visible[:2],1.)
                limit = 1.27 if stable else 1.65
                offset = np.linalg.norm((center(cand)-center(visible))/(visible[2:]-visible[:2]))
                if strict:
                    limit = 1.22 if stable else (1.48 if conf>.60 else 1.29)
                if min(ratio)<1/limit or max(ratio)>limit or offset>(.15 if stable else .38):
                    conf = 0.
            if conf:
                weight = min(.79,.26+.62*conf)
                if strict:
                    weight = min(.77,.07+.93*conf)
                target += weight*(cand-visible)*(.25 if stable else 1.)
            change = center(target)-center(box)
            v = np.r_[.6*delta[:2]+.4*change,delta[2]]
            velocity = v if k==1 else .45*velocity+.55*v
            if not n:
                velocity[2] = 1.+.88*(velocity[2]-1.)
            if strict and stable and np.linalg.norm(center(box)-center(ref))<.1*min(ref[2:]-ref[:2]):
                target = .73*target+.27*ref
            mask = stretch(key,base,target)
            if not cv2.countNonZero(mask):
                break
            action = 'detect' if conf else 'flow' if n else 'coast'
            if not strict and stable and np.linalg.norm(center(box)-center(ref))<.1*min(ref[2:]-ref[:2]):
                target = .73*target+.27*ref
            due = k%period==0
            if method=='guard' or strict:
                speed = np.linalg.norm(velocity[:2])/max(1,min(visible[2:]-visible[:2]))
                due = k-last_refresh >= (2 if speed>.21 else 4 if speed>.08 else 8)
            if due:
                last_refresh = k
                before = mask
                mask,action = renew(p,bgr,target,mask,method=='zoom')
                if strict and action=='sam':
                    alt = box_of(mask)
                    shape = (alt[2:]-alt[:2])/(visible[2:]-visible[:2])
                    offset = np.linalg.norm((center(alt)-center(visible))/(visible[2:]-visible[:2]))
                    if min(shape)<.68 or max(shape)>1.29 or offset>.18:
                        mask,action = before,'reject'
                if action=='sam':
                    key = mask
                    base = box_of(mask)
                    mix = .37 if conf else .79
                    if strict:mix = .25 if conf else .51
                    target = (1-mix)*target+mix*base
            box = target
            last = box_of(mask)
        previous = gray
        emit(k,mask,action)
