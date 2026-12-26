"""[INPUT] 本地 RGB 照片、YOLO26n-depth 及已保存的校准参数。
[OUTPUT] 原始与校准的米制深度数组、同色标可视化及说明。
[POS] 单张照片推理。无需加载深度标签、训练照片或 NYU 归档。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from nyu_eval import features, summarized
from multiscene import create_model
from calibrator import unpack_file, fix, SEED, MODES
from score_nyu import corrected, models


def infer(model,im,mode,nets):
    raw,aux=features(model,im,single=mode=='single')
    small=unpack_file(summarized(raw,im,aux))
    z=corrected(nets,small,raw)[mode]
    assert z.shape==im.shape[:2] and np.isfinite(z).all() and z.min()>0
    return raw[0],z


def save(im,original,z,folder,mode):
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'raw768.npy',original)
    np.save(folder/'corrected.npy',z)
    rulers=[0.,float(max(1,np.ceil(max(np.percentile(x,99) for x in [original,z]))))]
    def color(grid):
        gray=np.rint(np.clip(grid/rulers[1],0,1)*255).astype('uint8')
        return cv2.applyColorMap(gray,cv2.COLORMAP_VIRIDIS)
    # 裁色只作用于预览文件。数组中保留原始预测的每个像素。
    w=min(640,im.shape[1])
    h=max(1,round(im.shape[0]*w/im.shape[1]))
    panes=[cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)]
    for label,values in [('768',original),(mode,z)]:
        pane=color(cv2.resize(values,(w,h),interpolation=cv2.INTER_AREA))
        panes.append(pane)
    preview=np.hstack(panes)
    if w>=180:
        lower=np.full((44,3*w,3),255,np.uint8)
        for i,label in enumerate(['RGB','768 raw',mode+' / m']):
            cv2.putText(lower,label,(i*w+8,27),cv2.FONT_HERSHEY_SIMPLEX,.55,(65,42,12),1,cv2.LINE_AA)
        lut=color(np.linspace(0,rulers[1],w,dtype=np.float32)[None])
        lower[36:,2*w:]=lut
        preview=np.vstack([preview,lower])
    assert cv2.imwrite(str(folder/'preview.png'),preview)
    stats=dict(mode=mode,unit='m',shape=list(z.shape),input_views=1 if mode=='single' else 5,
               display_m=rulers,columns=['RGB','raw768','corrected'],median_m=float(np.median(z)))
    (folder/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
    print('结果已写入',folder,'数组单位为米，预览共用色标',rulers)


def main():
    parser=argparse.ArgumentParser(description='对一张室内照片进行离线深度推理和校准')
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='独立目录，同名结果会被覆盖')
    parser.add_argument('--mode',choices=MODES,default='single')
    args=parser.parse_args()
    fix(SEED)
    frame=cv2.imread(str(args.input))
    if frame is None:
        parser.error('无法读取输入图片')
    nets=models(args.mode)
    original,z=infer(create_model(),frame,args.mode,nets)
    save(frame,original,z,args.out,args.mode)


if __name__=='__main__':
    main()
