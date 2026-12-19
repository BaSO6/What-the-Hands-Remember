"""Plot all 845 post-action contact observations of the selected mug example."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

HERE=Path(__file__).resolve().parent
FONT=Path('/System/Library/Fonts/STHeiti Medium.ttc')
plt.rcParams.update({'font.family':fm.FontProperties(fname=FONT).get_name()
                     if FONT.is_file() else 'Noto Sans CJK SC',
                     'axes.unicode_minus':False})
paper='#FFFFFF'
ink='#142D3A'
gray='#456170'
teal='#087C70'
cloud='#E7EEF0'
orange='#D86421'
with (HERE/'results/mug.csv').open() as f:
    data={(int(r['ms']),-int(r['rx_bins']),int(r['ry_bins'])):int(r['left_mug'])
          for r in csv.DictReader(f) if r['world'].endswith('_26_t06')}
fig=plt.figure(figsize=(13.6,5.4),facecolor=paper)
def label(x,y,s,size=12,c=ink,**kw):
    fig.text(x,y,s,color=c,fontsize=size,va='center',**kw)
label(.025,.927,'左指与杯子的接触随动作组合和观察时刻改变',21)
label(.025,.855,'LIBERO  ·  26_t06  /  第 44 步   ·   首拍改变旋转命令，此后四拍沿用存档命令',12,gray)
for x,c,txt in [(.735,teal,'接触'),(.81,cloud,'未接触'),(.9,orange,'四格取点')]:
    fig.add_artist(Rectangle((x,.835),.012,.03,transform=fig.transFigure,
                             facecolor=c if c!=orange else 'none',edgecolor=c,lw=1.5))
    label(x+.017,.85,txt,10.5)
label(.025,.789,'纵轴为绕 X 轴减少的档数，横轴为绕 Y 轴增加的档数',11,gray)
for n,t in enumerate(range(50,251,50)):
    x=.073+.188*n
    ax=fig.add_axes([x,.298,.151,.380])
    m=np.array([[data[t,u,v] for v in range(13)] for u in range(13)])
    ax.imshow(m,cmap=ListedColormap([cloud,teal]),vmin=0,vmax=1,origin='lower',interpolation='nearest')
    ax.set_xticks([0,4,8,12]);ax.set_yticks([0,4,8,12])
    ax.set_xticks(np.arange(-.5,13,1),minor=True);ax.set_yticks(np.arange(-.5,13,1),minor=True)
    ax.grid(which='minor',color=paper,linewidth=.72)
    ax.tick_params(which='both',length=0,labelsize=10,colors=gray)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for u,v in [(0,0),(8,0),(0,8),(8,8)]:
        ax.add_patch(Rectangle((v-.43,u-.43),.86,.86,edgecolor=orange,fill=False,lw=1.8,zorder=5,clip_on=False))
    label(x+.0755,.724,f'{t} ms',13,ha='center')
    for y,prop in [(.187,(m[0,0]+m[8,8])/2),(.120,(m[0,8]+m[8,0])/2)]:
        label(x+.0755,y,f'{prop:.0%}',13,ink,ha='center')
label(.018,.187,'同改或同保留',11)
label(.018,.120,'只改一个轴',11)
label(.025,.042,'下方为两个手工分布的触杯概率。每个分布等概率选择两条命令，每轴均有一半机会改动 8 档。',11,gray)
fig.savefig(HERE/'mug.png',dpi=165)
