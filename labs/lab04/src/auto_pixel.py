"""[INPUT] 自动轨迹及可选的输出掩膜，原始 KITTI-MOTS 实例 PNG。
[OUTPUT] 各编号两两可见像素的交并比，供轨迹和分割质量核算。
[POS] 与生成端分开。即使某帧没有输出仍保留所有参考车身。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from zipfile import ZipFile
import numpy as np
from traffic_data import decode
from auto_segment import unpack,rect
from auto_detect import load


class PixelScores:
    def __init__(self,instances,seq,predictions=None):
        self.source=ZipFile(instances)
        self.stem=f'instances/{int(seq[1:]):04d}/'
        self.pred=load(predictions) if predictions else None
        self.total=0.
        self.count=0
        self.nonempty=0
        self.pixel_count=0
        self.mask_rows=[]

    def close(self):
        self.source.close()

    def __call__(self,t,labels,rows):
        from scipy.optimize import linear_sum_assignment
        raw=self.source.read(self.stem+f'{t:06d}.png')
        frame=decode(raw,-1)
        counts=np.bincount(frame.ravel(),minlength=2000)
        reference=[r[0]for r in labels]
        assert sorted(reference)==(np.flatnonzero(counts[1000:2000])+1000).tolist()
        self.count+=len(reference)
        if self.pred:
            saved=self.pred['frames'][t]
            assert [r[0] for r in rows]==[r[0] for r in saved]
            parts=map(unpack,saved)
            occupied=np.zeros_like(frame,dtype=np.uint8)
        else:
            parts=(rect(r,frame.shape) for r in rows)
        ious=np.zeros((len(reference),len(rows)))
        for j,(x,y,m) in enumerate(parts):
            if not m.size:
                continue
            a=frame[y:y+m.shape[0],x:x+m.shape[1]]
            assert x>=0 and y>=0 and a.shape==m.shape
            if self.pred:
                occupancy=occupied[y:y+m.shape[0],x:x+m.shape[1]]
                assert not np.any(occupancy&m)
                occupancy|=m
            pixels=a[m!=0]
            self.nonempty+=int(len(pixels)>0)
            self.pixel_count+=len(pixels)
            inter=np.bincount(pixels,minlength=2000)[reference]
            union=counts[reference]+len(pixels)-inter
            ious[:,j]=inter/union
        i,j=linear_sum_assignment(ious,maximize=True)
        self.total+=float(ious[i,j].sum())
        if len(i):
            self.mask_rows.extend([t,reference[ii],rows[jj][0],round(float(ious[ii,jj]),7)] for ii,jj in zip(i,j) if ious[ii,jj]>0)
        return ious
