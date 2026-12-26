"""[INPUT] 实测分数、带帧号的场景裁剪、两种方法的预测、课堂原片切换日志。
[OUTPUT] 报告与仓库共用的配对散点图、连续帧对照和质心轨迹。
[POS] 离线生成静态插图。按样例清单选择画面，图中数值直接取自记录。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
import argparse
import base64
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt, patheffects as pe
from traffic_metrics import BASE,read

INK,NEW,OLD,GOLD = '#172f38','#00786e','#b64b2d','#a47715'
FONT = next((family for family in ('Hiragino Sans GB','PingFang SC','Microsoft YaHei','SimHei',
                                   'Noto Sans CJK SC','Source Han Sans CN')
             if family in {f.name for f in font_manager.fontManager.ttflist}),None)
if not FONT:
    raise RuntimeError('绘图需要中文字体，可使用 Noto Sans CJK SC')
plt.rcParams.update({'font.family':FONT,'font.weight':300 if FONT=='Hiragino Sans GB' else 400,
                     'axes.titleweight':300 if FONT=='Hiragino Sans GB' else 400,
                     'axes.labelweight':300 if FONT=='Hiragino Sans GB' else 400,
                     'font.size':10.3,'text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'axes.unicode_minus':False,
                     'axes.linewidth':.7,'pdf.fonttype':42,'figure.facecolor':'white'})


def finish(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=280,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


def style(ax):
    for border in ('right','top'):
        ax.spines[border].set_visible(False)
    for border in ('left','bottom'):
        ax.spines[border].set_color('#7e9497')
    ax.set_axisbelow(True)
    ax.grid(color='#dce3e4',linewidth=.65)
    ax.tick_params(length=3,width=.7,pad=3)


def scatter(root,out,split):
    rows = [x for x in read(root/'videos.csv') if x['split']==split and int(x['tracks'])]
    fig,axes = plt.subplots(1,2,figsize=(7.32,2.84))
    fig.subplots_adjust(left=.085,bottom=.175,right=.987,top=.84,wspace=.33)
    for ax,kind,title in zip(axes,['U','K'],['路侧视频 · 框 IoU','车载视频 · 掩膜 IoU']):
        a,b = [{r['seq']:float(r['track_iou']) for r in rows if r['seq'][0]==kind and r['method']==method}
               for method in ['perspective','identity']]
        style(ax)
        ax.set_xlim(0,1)
        ax.set_ylim(0,1)
        ticks = np.arange(0,1.01,.2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.plot([0,1],[0,1],'--',linewidth=1.1,color='#6d8085',zorder=1)
        ax.set_xlabel('原透视预测',labelpad=2.8)
        ax.set_ylabel('融合跟踪',labelpad=2.8)
        ax.set_title(title+'（'+str(len(a))+' 段）',fontsize=11.6,pad=7)
        for key,x in a.items():
            y = b[key]
            plus = y>x
            ax.scatter(x,y,color=NEW if plus else OLD,marker='o' if plus else 'v',s=39 if plus else 49,
                       edgecolor='#ffffff',linewidth=.6,alpha=.92,zorder=2)
        ax.text(.965,.085,f'{sum(b[k]>a[k] for k in a)} 段提高',ha='right',va='bottom',
                transform=ax.transAxes,fontsize=10.6,color=INK)
    finish(fig,out,'paired')


def course(root,out):
    folder = root/'course'
    data = [x for x in read(folder/'positions.csv') if x['test']=='center' and 182<=int(x['source'])<=226]
    gate = [x for x in read(folder/'gate_positions.csv') if x['test']=='center' and 182<=int(x['source'])<=226]
    fig,ax = plt.subplots(figsize=(7.3,2.36))
    style(ax)
    ax.axvspan(192.5,212.5,color='#e9edea',zorder=-1)
    ax.axhline(400,color='#35454e',linewidth=1.1,linestyle=':',zorder=1)
    ax.text(182.5,403,'越线阈值',color=INK,fontsize=9.6)
    ax.text(202.5,462,'中央遮挡 193–212 帧',ha='center',fontsize=10.2)
    for src,kind,title,col,dash,width in [(data,'identity','融合跟踪',OLD,'-',1.9),
                                          (data,'perspective','透视预测',GOLD,'-',3.6),
                                          (gate,None,'按帧切换',NEW,'--',1.8)]:
        values = [(int(x['source']),float(x['cy'])) for x in src if not kind or x['method']==kind]
        x,y = zip(*values)
        ax.plot(x,y,dash,lw=width,color=col,label=title,solid_capstyle='round')
    ax.set_ylabel('质心纵坐标（像素）')
    ax.set_xlabel('原视频帧号',labelpad=2)
    ax.set_xlim(182,226)
    ax.set_ylim(344,478)
    ax.set_yticks([350,375,400,425,450,475])
    ax.set_xticks([185,190,195,200,205,210,215,220,225])
    ax.legend(loc='lower center',frameon=False,ncol=3,bbox_to_anchor=(.5,.99),fontsize=10.3)
    finish(fig,out,'course_center')


def panels(samples,out,key):
    chosen = [s for s in samples if s.get('figure')==key]
    if not chosen:
        return
    fig = plt.figure(figsize=(7.55,2.03*len(chosen)))
    for j,case in enumerate(chosen):
        picks = case['show']
        assert len(picks)==3
        y = 1-(j+1)/len(chosen)
        fig.text(.005,y+.919/len(chosen),case['caption'],fontsize=10.6,va='center')
        for i,time in enumerate(picks):
            snap, = [s for s in case['photos'] if s['frame']==time]
            ax = fig.add_axes([i*.335,y+.154/len(chosen),.328,.696/len(chosen)])
            im = cv2.imdecode(np.frombuffer(base64.b64decode(snap['photo']),np.uint8),cv2.IMREAD_COLOR)
            ax.imshow(im[:,:,::-1],extent=[0,704,396,0],aspect='auto')
            if snap['line'] is not None:
                ax.axhline(snap['line'],linestyle=(0,(5,3)),color='#ffffff',linewidth=1.)
            for c,paths in enumerate(snap['curves']):
                for path in paths:
                    x1,y1 = zip(*(path+[path[0]]))
                    ax.plot(x1,y1,color=['#ffe544','#ff6944','#14f6f3'][c],lw=1.15,
                            linestyle='-' if c!=1 else (0,(3.5,2)),solid_joinstyle='round',
                            path_effects=[pe.Stroke(linewidth=1.85,foreground='#132531dd'),pe.Normal()])
            ax.set_xlim(0,704)
            ax.set_ylim(396,0)
            ax.axis('off')
            fig.text(.164+i*.335,y+.071/len(chosen),
                     f"第 {time} 帧   {snap['old']:.3f} / {snap['new']:.3f}",
                     ha='center',va='center',fontsize=10.15)
    finish(fig,out,key)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=BASE)
    cli.add_argument('--samples',type=Path,help='traffic_cases.py 的 --cache 临时文件')
    cli.add_argument('--split',default='held',choices=['dev','held'])
    cli.add_argument('--out',type=Path)
    cli.add_argument('--course',type=Path,default=BASE)
    args = cli.parse_args()
    folder = args.out or args.root/'figures'
    folder.mkdir(parents=True,exist_ok=True)
    scatter(args.root,folder,args.split)
    course(args.course,folder)
    if args.samples:
        cases = json.loads(args.samples.read_text(encoding='utf-8'))
        for label in ['road','onboard']:
            panels(cases,folder,label)
