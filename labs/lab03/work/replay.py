"""[INPUT] fit_scene 保存的局部高斯、相机及参考渲染。
[OUTPUT] 回读误差表和两个局部模型的小幅环绕动画。
[POS] 加载固定三维参数，逐帧改变相机并重新投影，不读取目标照片。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from types import SimpleNamespace
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
from fit_scene import cam,OUT,composite,write,_TEST

def viewpoint(i,t):
    a=cam(i)
    # 以视轴前方的点为支点，环绕幅度受两张初始化照片的视野限制。
    pivot=np.array([0.,0.,3.4])
    Q=Rotation.from_rotvec([.011*np.sin(2*t),.024*np.sin(t),0]).as_matrix()
    return SimpleNamespace(K=a.K,R=Q@a.R,t=Q@(a.t-pivot)+pivot)

def main():
    table=[];models={}
    for i in _TEST:
        g=np.load(OUT/f'fit_{i}.npz')['gaussians'].astype(np.float64)
        assert g.shape==(64800,16) and np.isfinite(g).all()
        models[i]=g
        saved=np.asarray(Image.open(OUT/f'pred_{i}.png')).astype(float)/255
        err=np.abs(composite(g,i)[1]-saved)
        table.append(dict(id=i,mean_abs_8bit=err.mean()*255,max_abs_8bit=err.max()*255))
    write('replay.csv',table)
    print(table,flush=True)
    assert max(r['mean_abs_8bit'] for r in table)<.4
    frames=[]
    for t in np.linspace(0,2*np.pi,60,endpoint=False):
        frame=Image.new('RGB',(564,518),(18,24,31))
        pen=ImageDraw.Draw(frame)
        for x,i in [(8,12),(286,60)]:
            _,rgb,_=composite(models[i],viewpoint(i,t))
            pic=Image.fromarray(np.rint(rgb*255).astype(np.uint8)).resize((270,480),Image.Resampling.LANCZOS)
            frame.paste(pic,(x,8))
            pen.text((x+3,494),f'Poster   /   {i:05d}     +     local orbit',fill='#f2f6fe',font_size=14)
        frames.append(frame)
    frames[0].save(OUT/'orbit.gif',save_all=True,append_images=frames[1:],duration=70,loop=0,disposal=2)

if __name__=='__main__':main()
