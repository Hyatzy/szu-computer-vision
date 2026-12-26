"""[INPUT] 自动纸面检测、自标定、玻璃边线、纸色约束与角点扰动、跨场景手机与 Depth8 复算数据。
[OUTPUT] 报告与项目主页使用的同源对照图。
[POS] 只从实测文件和原图绘制，不将显示范围或截色用于评价。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fonts
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from selfcal import OUT, ROOT, VIEW, SCALE, load_pairs, project, rays, CENTER
from paper import table,camera,TAGS,markers
from multiscene import DATA,create_model,predict

INK='#162e3e'
OLD='#aa4c23'
TEAL='#00796f'
BLUE='#346497'
GRAY='#637685'


def style():
    f=Path('/Applications/Microsoft Word.app/Contents/Resources/DFonts/SimHei.ttf')
    if f.is_file():
        fonts.fontManager.addfont(str(f))
    names={a.name for a in fonts.fontManager.ttflist}
    family=next((v for v in ('SimHei','Microsoft YaHei','Hiragino Sans GB','Noto Sans CJK SC',
                    'Source Han Sans SC','WenQuanYi Zen Hei') if v in names),None)
    plt.rcParams.update({'font.family':['DejaVu Sans']+([family] if family else []),
         'font.size':11.5,'axes.titlesize':12,'axes.labelcolor':INK,'axes.edgecolor':'#95a5ae',
         'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,
         'text.color':INK,'axes.titlecolor':INK,'xtick.color':INK,'ytick.color':INK,
         'legend.frameon':False,'savefig.facecolor':'white','axes.unicode_minus':False})
    return bool(family)


CN=style()
def caption(cn,en):
    return cn if CN else en


def save(fig,name):
    fig.savefig(OUT/name,dpi=190,bbox_inches='tight',pad_inches=.065)
    plt.close(fig)


def cam_plot():
    fig,(ax,chart)=plt.subplots(1,2,figsize=(10.9,3.7),width_ratios=[1.15,1],layout='constrained')
    a,b=2,6
    pair=load_pairs()[a,b][1::2]
    im1,im2=(cv2.imread(str(VIEW/f'{i:02}.png'),0) for i in (a,b))
    gap=40
    stack=np.vstack([im1,np.full((gap,2048),244,'uint8'),im2])
    ax.imshow(stack,cmap='gray',vmin=0,vmax=255)
    xy=(pair+.5)/SCALE-.5
    selected=xy[np.argsort(xy[:,0])[np.linspace(2,len(xy)-2,13,dtype=int)]]
    for x,y,u,v in selected:
        ax.plot([x,u],[y,v+600+gap],lw=1,color='#00d6be',alpha=.87)
        ax.scatter([x,u],[y,v+600+gap],s=20,c='#ffb24f',ec=INK,lw=.55,zorder=3)
    for i,y in ((a,40),(b,680)):
        ax.text(34,y,f'{i:02}',va='top',color='white',fontsize=11,
            bbox=dict(facecolor=INK,edgecolor='none',alpha=.92,pad=4))
    ax.axis('off')
    data=table(OUT/'holdout.csv')
    for key,lab,color in [('exif','EXIF',OLD),('center',caption('仅焦距和主点','Pinhole'),BLUE),
                            ('principal',caption('加入径向畸变','With radial distortion'),TEAL)]:
        x=np.sort([float(v[key]) for v in data])
        chart.plot(x,np.arange(1,len(x)+1)/len(x),color=color,lw=2.3,label=lab)
    chart.axhline(.5,color=GRAY,ls='--',lw=.8)
    chart.set(xlim=(0,10),ylim=(0,1.02),yticks=np.linspace(0,1,6),
        xlabel=caption('留出匹配点的位置误差（像素）','Held-out error (px)'),
        ylabel=caption('累计占比','Cumulative proportion'))
    chart.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
    chart.legend(loc='lower right',fontsize=10.4)
    chart.grid(alpha=.15)
    save(fig,'intrinsics.png')


def paper_plot():
    fig,axes=plt.subplots(1,6,figsize=(11.5,2.62),layout='constrained')
    rows=table(OUT/'paper_corners.csv')
    t=camera()
    p=markers()
    files=sorted((ROOT/'photos').glob('*.jpg'))
    for j,ax in enumerate(axes):
        if j%3==0:
            im=cv2.imread(str(files[j//3]))[:,:,::-1]
        # 将无畸变坐标投回原始手机图片，保留真实的窗帘和相邻纸边。
        def path(key):
            q=np.array([[float(r['x']),float(r['y'])] for r in rows if r['method']==key and r['point']==TAGS[j]])
            r=np.linspace(0,1,36,endpoint=False)[None,:,None]
            q=(q[:,None,:]*(1-r)+np.roll(q,-1,0)[:,None,:]*r).reshape(-1,2)
            uv=project(np.column_stack(((q-np.array([639.5,479.5])-t[3:])/t[0],np.ones(len(q)))),t)
            return (uv+.5)*3.2-.5
        pts=path('gate')
        x,y=np.mean(p[j],axis=0)*3.2
        size=np.ptp(p[j,:,1])*3.2
        u,v=max(0,int(x-size*.437)),max(0,int(y-size*.58))
        crop=im[v:int(y+size*.58),u:int(x+size*.437)]
        ax.imshow(crop)
        if j==5:
            q=path('wide')-[u,v]
            ax.plot(*np.vstack([q,q[0]]).T,c='#ed551f',lw=1.8,ls='--')
        q=pts-[u,v]
        ax.plot(*np.vstack([q,q[0]]).T,c='#00927e',lw=1.15)
        ax.scatter(*q[::36].T,s=14,c='#f5b042',ec=INK,lw=.5,zorder=5)
        ax.axis('off')
        ax.set_title(TAGS[j],fontweight='bold',pad=4)
    save(fig,'paper_edges.png')


def anchor_plot():
    data=table(OUT/'geometry_points.csv')
    fig,axes=plt.subplots(1,2,figsize=(9,2.85),layout='constrained')
    colors=LinearSegmentedColormap.from_list('warm',['#f3f8f8','#a5d1ce','#438c89','#0d4f55'])
    for ax,s in zip(axes,'AB'):
        matrix=np.full((3,3),np.nan)
        for row in data:
            if row['method']=='gate_height' and row['protocol']=='rotate_anchor' and row['reference'][0]==s:
                i,j=int(row['reference'][1])-1,int(row['target'][1])-1
                matrix[i,j]=float(row['abs_m'])*100
        names=[s+str(i+1) for i in range(3)]
        ax.imshow(matrix,cmap=colors,aspect='auto',vmin=0,vmax=3.3)
        ax.set(xticks=range(3),yticks=range(3),xticklabels=names,yticklabels=names,
               ylabel=caption('已知距离','Reference'),xlabel=caption('待估距离','Target'))
        for i,j in np.ndindex((3,3)):
            label='—' if i==j else f'{matrix[i,j]:.2f}'
            ax.text(j,i,label,ha='center',va='center',fontsize=13,
                    color='white' if matrix[i,j]>1.9 else INK,fontweight='bold' if i==0 else 'normal')
        ax.tick_params(length=0,pad=5)
        for edge in ax.spines.values():edge.set_visible(False)
    save(fig,'anchor.png')


def rgbd_plot():
    image=sorted((DATA/'images/val').glob('*.jpg'))[3]
    ref=cv2.imread(str(DATA/'depth/val'/(image.stem+'.png')),-1).astype(float)/1000
    bgr=cv2.imread(str(image))
    maps=predict(create_model(),bgr)
    k=float(next(r['k'] for r in table(OUT/'depth8_factors.csv') if r['method']=='square640_flip'))
    best=k*maps[2]
    expected=next(r for r in table(OUT/'depth8_per_image.csv') if
        r['frame']=='V4' and r['method']=='square640_flip' and r['cal']=='train')
    assert abs(abs(best-ref).mean()-float(expected['mae']))<1e-5
    fig,ax=plt.subplots(1,4,figsize=(11.4,2.8),layout='constrained')
    ax[0].imshow(bgr[:,:,::-1]);ax[0].set_title('V4   /   RGB')
    for a,v,name in zip(ax[1:],[maps[0],best,ref],['768',caption('640 翻转校准','640 + flip, scaled'),'Kinect']):
        m=a.imshow(v,cmap='viridis',vmin=.5,vmax=3)
        a.set_title(name)
    for a in ax:a.axis('off')
    fig.colorbar(m,ax=ax,shrink=.76,label='m',pad=.012)
    save(fig,'v4.png')


def phone_plot():
    info=table(OUT/'phone_points.csv')
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.),layout='constrained',sharey=True)
    for scene,ax in zip('AB',axes):
        with (OUT/f'phone_{scene}.ply').open('rb') as file:
            for _ in range(32):
                if file.readline().strip()==b'end_header':break
            else:raise ValueError('PLY 文件头无法识别')
            cloud=np.fromfile(file,dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
        x,y,z=cloud['xyz'].T
        ax.scatter(x,z,c=cloud['rgb']/255.,s=.48,lw=0,alpha=.8)
        for r in info:
            if not (r['lens']=='original' and r['h']==r['w']=='640' and r['flip']=='0'
                    and r['fit']=='affine' and r['reference']=='A4' and r['target'][0]==scene):
                continue
            j=TAGS.index(r['target'])
            label=table('measurements.csv')[j]
            ray=rays(np.array([[float(label['x']),float(label['y'])]]),camera())[0]
            px=ray[0]*float(r['prediction'])/ray[2]
            depth=float(r['prediction'])
            ax.scatter(px,depth,s=42,c=OLD,edgecolors='white',linewidths=.75,zorder=3)
            ax.annotate(r['target'],(px,depth),xytext=(7,3),textcoords='offset points',
                        fontsize=10,color=INK,bbox=dict(fc='white',ec='none',alpha=.85,pad=1))
        ax.set_aspect('equal',adjustable='box')
        ax.set(xlim=(-4.6,4.6),ylim=(0,6.2),xlabel='X (m)')
        ax.text(.03,.95,scene,color=INK,fontsize=13,fontweight='bold',va='top',transform=ax.transAxes)
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Z (m)')
    save(fig,'phone_clouds.png')


def joint_plot():
    labels=table(OUT/'joint_lines.csv')
    fig,(scene,chart,panel)=plt.subplots(1,3,figsize=(11.3,3.4),width_ratios=[.80,1.24,1.35],layout='constrained')
    src=sorted((ROOT/'photos').glob('*.jpg'))[-1]
    im=cv2.resize(cv2.imread(str(src)),(960,1280),interpolation=cv2.INTER_AREA)
    scene.imshow(im[:1040,:,::-1])
    for side in ['0','1']:
        part=[r for r in labels if r['model']=='joint' and r['side']==side]
        x=np.array([float(r['x']) for r in part])
        y=np.array([float(r['y']) for r in part])
        scene.plot(x,y,lw=2,color='#ffbb42')
    scene.axis('off')
    scene.set_title(caption('玻璃隔墙的两条长边','Two glass edges'))
    for mode,lab,c in [('exif','EXIF',GRAY),('far',caption('远景','Distant'),OLD),('joint',caption('联合','Joint'),TEAL)]:
        x=np.sort([abs(float(r[key])) for r in labels if r['model']==mode and r['holdout']=='1'
                   for key in ('residual0','residual1')])
        y=np.arange(1,len(x)+1)/len(x)
        chart.plot(x,y,lw=2.2,color=c,label=lab)
    chart.set(xlabel=caption('距拟合直线的偏差（像素）','Deviation (px)'),xlim=(0,2.6),ylim=(0,1.04))
    chart.set_title(caption('留出边缘点的累计比例','Held-out edge points'))
    chart.yaxis.set_major_formatter(PercentFormatter(1))
    chart.grid(axis='y',color='#dce4e4',lw=.6)
    chart.legend(loc='lower right',fontsize=10)
    stamps=table(OUT/'joint_points.csv')
    y=np.arange(6)
    for name,alias,shade,shift in [('far',caption('远景','Distant'),OLD,-.17),
                                   ('joint',caption('联合','Joint'),TEAL,.17)]:
        p=[r for r in stamps if r['model']==name and r['method']=='pose']
        val=100*np.array([float(r['abs_m']) for r in p])
        panel.barh(y+shift,val,height=.30,label=alias,color=shade,zorder=3)
    panel.set(yticks=y,yticklabels=TAGS,xlim=(0,12),xlabel=caption('绝对误差（厘米）','Absolute error (cm)'))
    panel.set_title(caption('同一批纸面的姿态测距','A4 pose at six points'))
    panel.invert_yaxis()
    panel.grid(axis='x',color='#dce4e4',lw=.6,zorder=0)
    panel.legend(loc='lower right',fontsize=10)
    save(fig,'joint.png')


def edge_plot():
    from stability import SEED, COUNT, calibration, color_refine, refine, choose, intersections
    unit=np.random.default_rng(SEED).uniform(-1,1,(COUNT,6,4,2))
    with np.load(OUT/'edge_trials.npz',allow_pickle=False) as archive:
        data=archive['r4']
    theta=calibration()
    truth=np.array([float(r['meters']) for r in table('measurements.csv')])
    predictions=.297*theta[0]/data[:,:,:,1]
    errors=100*np.abs(predictions-truth).mean(2)
    # 选梯度法误差第 950 小的一次，共用相同起点作局部展示。
    case=np.argsort(errors[:,0])[int(.95*COUNT)-1]
    fig=plt.figure(figsize=(11.3,3.65),layout='constrained')
    gs=fig.add_gridspec(2,2,width_ratios=[1.2,1])
    for row,(i,indices,y0,title) in enumerate([
        (2,[3,2],1687,caption('A3 下沿与地面倒影','A3 lower edge')),
        (5,[0,1],1321,caption('B3 上沿与百叶窗','B3 upper edge'))]):
        ax=fig.add_subplot(gs[row,0])
        img=cv2.imread(str(sorted((ROOT/'photos').glob('*.jpg'))[i//3]))
        q=markers()[i]+4*unit[case,i]
        alt={r:refine(img,q,r) for r in (18,9)}
        gradient=alt[choose(alt,theta)]
        raw=(markers()[i]+.5)*3.2-.5
        x0=int(np.mean(raw[:,0]))
        l=x0-151
        top=y0-30
        ax.imshow(img[top:top+60,l:l+302,::-1])
        for j,(edges,c) in enumerate([(gradient,'#ff9a29'),(color_refine(img,q),'#00e0b8')]):
            quad=intersections(edges,theta)[0]
            uv=(quad-CENTER-theta[3:])/theta[0]
            ends=(project(np.column_stack([uv,np.ones(4)]),theta)+.5)*3.2-.5
            xy=ends[indices]-[l,top]
            ax.plot(*xy.T,lw=1.9,color=c,linestyle='--' if j==0 else '-')
        ax.axis('off')
        ax.set_title(title)
    ax=fig.add_subplot(gs[:,1])
    for j,c,label in [(0,OLD,caption('梯度法','Gradient')),(1,TEAL,caption('加入纸色','Paper color'))]:
        x=np.sort(errors[:,j])
        y=np.arange(1,COUNT+1)/COUNT
        ax.plot(x,y,lw=2.5,color=c,label=label)
        pos=int(.95*COUNT)-1
        ax.scatter([x[pos]],[y[pos]],s=34,color=c,edgecolors='white',zorder=4)
        ax.text(x[pos]+.08,.858,f'{x[pos]:.2f}',color=c,fontsize=11,fontweight='bold')
    ax.set(xlim=(1,5.7),ylim=(0,1.04),xlabel=caption('正面近似的六点 MAE（厘米）','MAE (cm)'))
    ax.set_title(caption('1,000 次扰动的累计比例','1,000 paired trials'))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y',color='#dce4e4',lw=.6)
    ax.axhline(.95,ls='--',color=GRAY,lw=.8,zorder=0)
    ax.legend(loc='lower right',fontsize=10.5)
    save(fig,'edge_stability.png')


def auto_plot():
    from auto_paper import quad
    rows=[r for r in table(OUT/'auto_detections.csv') if r['variant']=='original']
    fig,axes=plt.subplots(1,2,figsize=(11.4,3.95),layout='constrained')
    files=sorted((ROOT/'photos').glob('*.jpg'))
    for ax,s,path in zip(axes,'AB',files):
        small=cv2.resize(cv2.imread(str(path)),(1280,960),interpolation=cv2.INTER_AREA)
        ax.imshow(small[:,:,::-1])
        for r in rows:
            if r['scene']!=s:
                continue
            q=quad(r)
            loop=np.vstack([q,q[0]])
            ax.plot(*loop.T,c='#053730',lw=3.2,alpha=.9)
            ax.plot(*loop.T,c='#5ff4cb',lw=1.65)
            ax.scatter(*q.T,s=11,color='white',edgecolors='#06443d',linewidths=.6,zorder=3)
            center=q[:,0].mean()
            bottom=q[:,1].max()
            label=f"{float(r['front_m']):.3f} m"
            # 细线把读数连接到本张纸，避免相邻数值遮挡或混淆。
            ax.annotate(label,(center,bottom+3),xytext=(center-40 if center<605 else center,bottom+61),
                        ha='center',va='center',color='white',fontsize=10.7,
                        bbox=dict(boxstyle='round,pad=.24',fc='#083d37',ec='white',lw=.6),
                        arrowprops=dict(arrowstyle='-',lw=1.15,color='#083d37',shrinkB=0))
        ax.set(xlim=(196,1260),ylim=(857,206))
        ax.axis('off')
        ax.set_title(s+'   '+(caption('办公室地面','Office floor') if s=='A' else caption('会议桌','Conference table')))
    save(fig,'auto_paper.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--skip-rgbd',action='store_true')
    args=parser.parse_args()
    cam_plot()
    paper_plot()
    anchor_plot()
    phone_plot()
    joint_plot()
    edge_plot()
    auto_plot()
    if not args.skip_rgbd:
        rgbd_plot()
