"""[INPUT] 00060 开发视角与非检验相邻视图。
[OUTPUT] 搜索图像采样步长、训练步数与二维方差时的质量记录。
[POS] 只使用开发视角比较配置，不读取另六张评分图。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import numpy as np
from fit_scene import fit,metrics,reference,trace,write
def main():
    np.seterr(over='ignore',invalid='ignore',divide='ignore')
    rows=[]
    for step in (2,1):
        for steps in ([22,55,88] if step==2 else [44]):
            _,g,_=fit(60,steps,step)
            ref=reference(60)
            for blur in (.045,.095,.16):
                rows.append(dict(stride=step,steps=steps,blur=blur,**metrics(trace(g,60,blur=blur),ref)))
    write('dev.csv',rows)
if __name__=='__main__':main()
