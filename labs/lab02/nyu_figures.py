"""[INPUT] NYU 开发集曲线、测试逐图指标和按房间重抽的区间。
[OUTPUT] 训练过程、测试图配对误差及跨数据集统一定标后的逐图误差。
[POS] 只读已保存的 CSV。原始照片、显示范围和颜色均不进入指标计算。
[PROTOCOL]: Update this header on change, then check CLAUDE.md
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from calibration_figures import caption,OLD,TEAL,BLUE,GRAY,INK

BASE=Path(__file__).resolve().parent/'results/nyu'


def read(path,**filters):
    with (BASE/path).open(encoding='utf-8-sig') as stream:
        return [r for r in csv.DictReader(stream) if all(r[k]==v for k,v in filters.items())]


def save(fig,name):
    fig.savefig(BASE/name,dpi=190,bbox_inches='tight',pad_inches=.075)
    plt.close(fig)


def series(rows,method,key='mae'):
    return np.array([float(r[key]) for r in rows if r['method']==method])


def names():
    return [('square768',caption('768 原始','768 raw'),OLD),
            ('single',caption('单次校准','One view'),TEAL),
            ('fusion',caption('五次校准','Five views'),BLUE)]


def learning():
    fig,(ax,chart)=plt.subplots(1,2,figsize=(10.8,3.75),layout='constrained')
    for name,label,color in names()[1:]:
        dev=read('history.csv',model=name)
        x=[int(r['epoch']) for r in dev]
        y=[100*float(r['dev_mae']) for r in dev]
        i=int(np.argmin(y))
        ax.plot(x,y,lw=2,c=color,label=label)
        ax.scatter(x[i],y[i],s=48,edgecolors='white',c=color,zorder=5)
    ax.set(xlabel=caption('训练轮次','Epoch'),ylabel=caption('平均绝对误差（厘米）','MAE (cm)'),xticks=[1,5,10,15,20,22])
    ax.set_title(caption('训练房间内的开发误差','Development rooms'))
    ax.grid(axis='y',color='#dde5e8',lw=.7)
    ax.legend()
    rows=read('per_image.csv')
    for name,label,color in names():
        x=np.sort(series(rows,name))*100
        y=np.arange(1,len(x)+1)/len(x)
        chart.plot(x,y,lw=2.1,color=color,label=label)
    limit=100*max(np.quantile(series(rows,name),.99) for name,_,_ in names())
    chart.set(xlim=(0,5*np.ceil(limit/5)),ylim=(0,1.025),
              xlabel=caption('单幅图的 MAE（厘米）','Image MAE (cm)'))
    chart.set_title(caption('测试图的累计比例','Test frames'))
    chart.yaxis.set_major_formatter(PercentFormatter(1))
    chart.grid(axis='y',color='#dde5e8',lw=.7)
    chart.legend(loc='lower right')
    save(fig,'learning.png')


def paired():
    fig,(left,right)=plt.subplots(1,2,figsize=(11.3,3.9),width_ratios=[1,1.26],layout='constrained')
    tests=read('per_image.csv',shared='0')
    a=series(tests,'square768')*100
    b=series(tests,'fusion')*100
    assert [r['idx'] for r in tests if r['method']=='square768']==[r['idx'] for r in tests if r['method']=='fusion']
    lim=10*np.ceil(max(a.max(),b.max())/10)
    left.scatter(a[a>b],b[a>b],s=11,c=TEAL,alpha=.64,label=caption('降低','Better'),linewidth=0)
    left.scatter(a[a<=b],b[a<=b],s=11,c=OLD,alpha=.72,label=caption('未降低','Not better'),linewidth=0)
    left.plot([0,lim],[0,lim],ls='--',color=GRAY,lw=1)
    left.set(xlim=(0,lim),ylim=(0,lim),xlabel=caption('768 原始 MAE（厘米）','768 MAE (cm)'),
             ylabel=caption('五次校准 MAE（厘米）','Five views MAE (cm)'))
    left.set_title(caption('排除重复房间后的逐图配对','Matched images in disjoint rooms'))
    left.xaxis.set_major_locator(MaxNLocator(nbins=5))
    left.yaxis.set_major_locator(MaxNLocator(nbins=5))
    left.legend(loc='upper left',fontsize=10.5)
    labels=[];pts=[]
    for i,(m,lab) in enumerate([
        ('square640_flip_d8',caption('640 翻转','640 flip')),
        ('rect768_flip_d8',caption('矩形翻转','Rect. flip')),
        ('single',caption('单次校准','One view')),
        ('fusion',caption('五次校准','Five views'))]):
        labels.append(lab)
        for off,ref,col,n in ((-.15,'filled',TEAL,caption('补全','Filled')),
                              (.15,'raw',BLUE,caption('传感器','Sensor'))):
            row=read('metrics.csv',method=m,subset='disjoint',reference=ref)[0]
            x,lo,hi=[100*float(row[k]) for k in ('diff','lo','hi')]
            pts.extend([lo,hi])
            right.hlines(i+off,lo,hi,color=col,lw=2)
            right.scatter(x,i+off,s=42,color=col,ec='white',lw=.7,zorder=4,label=n if i==0 else None)
    right.axvline(0,lw=1.1,color=GRAY,ls='--')
    right.grid(axis='x',color='#dde5e8',lw=.7)
    right.set_ylim(4.35,-.6)
    right.set(yticks=np.arange(4),yticklabels=labels,xlabel=caption('与原始 768 的 MAE 差值（厘米）','Delta vs 768 (cm)'))
    right.set_title(caption('按房间重抽的 95% 区间','95% room bootstrap intervals'))
    right.legend(loc='lower center',ncol=2,fontsize=10.5)
    save(fig,'paired.png')


def external():
    cases=[('square768','fixed',caption('768 原始','768 raw'),OLD),
           ('square640_flip','four',caption('640 翻转校准','640 flip'),GRAY),
           ('single','four',caption('单次学习定标','Single + scale'),TEAL),
           ('fusion','four',caption('五次学习定标','Fusion + scale'),BLUE)]
    fig,chart=plt.subplots(figsize=(10.9,3.45),layout='constrained')
    for i,(mode,adapt,label,color) in enumerate(cases):
        r=read('external/metrics.csv',method=mode,adapt=adapt)[0]
        values=[100*float(r[k]) for k in ('V1','V2','V3','V4','mae')]
        x=np.arange(5)+(i-1.5)*.19
        chart.bar(x,values,width=.175,color=color,label=label,zorder=3)
        for u,v in zip(x,values):
            chart.text(u,v+.7,f'{v:.1f}',fontsize=9.7,ha='center',va='bottom')
    chart.set(xticks=np.arange(5),xticklabels=['V1','V2','V3','V4',caption('等权均值','Mean')],
              ylabel=caption('MAE（厘米）','MAE (cm)'))
    chart.set_ylim(0,chart.get_ylim()[1]*1.19)
    chart.axvline(3.5,ls='--',lw=.9,color=GRAY)
    chart.grid(axis='y',color='#dde5e8',lw=.7)
    chart.legend(loc='upper center',ncol=4,fontsize=10.7)
    save(fig,'external.png')


if __name__=='__main__':
    learning()
    paired()
    external()
