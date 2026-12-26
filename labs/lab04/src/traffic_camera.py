"""[INPUT] 当前与上一张灰度图像。
[OUTPUT] 由全图分布的角点拟合的相机运动假设与支持比例。
[POS] 只在相机大幅运动且有足够一致的图像证据时引导小目标的初始位移。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import cv2
import numpy as np


def camera_motion(old,new):
    scale = .5
    a,b = [cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
           for im in (old,new)]
    corners = cv2.goodFeaturesToTrack(a,480,.009,7,blockSize=5)
    if corners is None or len(corners)<24:
        return None
    params = dict(winSize=(21,21),maxLevel=3,criteria=(3,24,.02))
    dest,ok,err = cv2.calcOpticalFlowPyrLK(a,b,corners,None,**params)
    back,good,_ = cv2.calcOpticalFlowPyrLK(b,a,dest,corners.copy(),
                                           flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**params)
    keep = (ok[:,0]>0)&(good[:,0]>0)&(err[:,0]<38)&(np.linalg.norm((corners-back)[:,0],axis=1)<1.4)
    if keep.sum()<20:
        return None
    src = corners[keep,0]/scale
    dst = dest[keep,0]/scale
    hom,hit = cv2.findHomography(src,dst,cv2.RANSAC,3.8,maxIters=300)
    if hom is None or hit.sum()<20 or hit.mean()<.38:
        return None
    return hom,float(hit.mean())


def camera_at(hypothesis, point):
    if hypothesis is None:
        return np.zeros(2)
    H,support = hypothesis
    destination = H@np.r_[point,1.]
    if abs(destination[2])<.1:
        return np.zeros(2)
    shift = destination[:2]/destination[2]-point
    return shift if np.linalg.norm(shift)<160 else np.zeros(2)
