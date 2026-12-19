import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from pathlib import Path
from matplotlib.ticker import PercentFormatter
for font in ['/System/Library/Fonts/STHeiti Medium.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc','/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']:
    if Path(font).is_file():
        fm.fontManager.addfont(font); face=fm.FontProperties(fname=font).get_name();break
else: face='Noto Sans CJK SC'
ink='#122E42';gray='#546A7B';grid='#DCE5E9';teal='#00806D';red='#C75131';blue='#3866B4';purple='#7C57A3';gold='#BA8100'
mpl.rcParams.update({'font.family':['DejaVu Sans',face],'font.size':11,'axes.titleweight':'bold','text.color':ink,'axes.labelcolor':gray,'axes.edgecolor':grid,'xtick.color':gray,'ytick.color':gray,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.labelpad':7})
def read(group,sc='all'):
    d=pd.read_csv('results/'+group+'/averages.csv')
    return d[(d.scope==sc)&(d.menu=='full')]
fig=plt.figure(figsize=(14,9.2),dpi=145)
fig.text(.056,.948,'普通历史表示的条件投影与定向删除',size=23,weight='bold')
fig.text(.056,.902,'OpenVLA · LIBERO-Long    /    已有 40 个开发世界    /    按任务留出    /    3 个训练种子取均值    /    七选一终局回放',size=12,color=gray)
fig.add_artist(plt.Line2D([.056,.964],[.883,.883],lw=1,color=grid))
def panel(coords,title):
    a=fig.add_axes(coords);a.set_title(title,loc='left',fontsize=14,pad=13)
    a.set_axisbelow(True);a.grid(axis='y',color=grid,linewidth=.8);a.tick_params(length=0,pad=6);return a
a=panel([.075,.579,.355,.213],'A    当前输入的平均成功率最高')
v=read('history').rate.to_numpy()*100
a.set_ylim(48,76);a.set_yticks([50,55,60,65,70,75]);a.yaxis.set_major_formatter(PercentFormatter(100,0))
a.set_xticks(range(4),['当前','真实八步','重复当前','打乱历史']);a.set_xlim(-.46,3.46)
a.axhline(65,color=gray,ls='--',lw=1.25)
for i,k in enumerate(v):
    color=teal if i==0 else blue
    a.plot([i,i],[65,k],lw=3.2,color=color)
    a.scatter(i,k,color=color,s=55,zorder=3)
    a.text(i,k+(2 if k>65 else -3.4),f'{k:.2f}%',color=color,weight='bold',ha='center')
a.text(.06,65.85,'原策略 65%',color=gray,size=9.5)
a=panel([.543,.579,.409,.213],'B    秩 4 时，条件投影与全局投影的效用持平')
v=read('projection')
x=np.arange(6);rs=[1,2,4,8,16,24]
for code,label,c,m in [('PCA','PCA',teal,'o'),('Global','全局监督',blue,'s'),('Conditional','条件投影',red,'D'),('EncoderShared','条件编码器',purple,'^')]:
    vals=v[v.method==code].sort_values('rank').U.values
    a.plot(x,vals,color=c,marker=m,lw=2.1 if code=='Conditional' else 1.6,markersize=5,label=label,clip_on=False,markerfacecolor=c if code!='Global' else 'white')
a.set_xticks(x,rs);a.set_xlabel('保留秩');a.set_ylabel('总效用  R − 2H');a.set_ylim(-10,1);a.set_yticks([-10,-8,-6,-4,-2,0]);a.axhline(-9,color=gray,ls='--',lw=1.1);a.text(.7,-8.7,'全秩  −9',color=gray,size=9)
a.legend(loc='upper center',ncol=4,frameon=False,fontsize=10,handlelength=1.4,columnspacing=1.1)
a=panel([.075,.178,.355,.236],'C    条件投影的换向收益被新增干预抵消')
a.set_xlim(-.52,3.52);a.set_ylim(-8,8);a.set_yticks([-6,-3,0,3,6]);a.axhline(0,color=gray,lw=1)
d=pd.read_csv('results/projection/rank4_switches.csv')
d=d[d.scope=='all'].groupby('change').dU.sum()
y=[d['switch'],d['cancel'],d['start'],d.sum()]
a.set_xticks(range(4),['更换方向','取消干预','开始干预','合计'])
for i,k in enumerate(y):
    col=teal if k>0 else red if k<0 else gray
    a.bar(i,k,width=.5,color=col)
    a.text(i,k+(.63 if k>=0 else -1.4),f'{k:+d}' if k else '0',ha='center',weight='bold',color=col)
a.set_ylabel('相对全局投影的效用变化');a.set_xlabel('秩 4，三个种子合计')
a=panel([.543,.178,.409,.236],'D    删除条件方向的影响随样本与读出器变化')
a.set_ylim(-2.5,5);a.set_yticks([-2,-1,0,1,2,3,4]);a.set_xlim(-.43,3.43);a.axhline(0,color=gray,lw=1.1)
for j,(code,lab,col) in enumerate([('removeConditional','删条件方向',red),('random','删随机方向',blue),('removePCA','删 PCA 方向',teal)]):
    vals=[]
    for group,scope in [('ablation','all'),('transfer','all'),('ablation','no02'),('transfer','no02')]:
        r=read(group,scope);z=r[r['rank']==4].set_index('variant').U
        vals.append(z[code]-z['original'])
    p=np.arange(4)+.22*(j-1)
    a.bar(p,vals,width=.2,label=lab,color=col)
    if j==0:
        for xx,k in zip(p,vals):a.text(xx,k+(.17 if k>0 else -.53),f'{k:+.2f}',ha='center',weight='bold',color=col,fontsize=9.5)
a.set_xticks(range(4),['全秩头\n全部','原 GRU\n全部','全秩头\n去 02 重训','原 GRU\n去 02 重训']);a.set_ylabel('删除 4 维后的效用变化')
a.legend(loc='upper right',ncol=3,frameon=False,fontsize=9.6,handlelength=1.3,columnspacing=1)
fig.add_artist(plt.Line2D([.056,.964],[.092,.092],lw=1,color=grid))
fig.text(.056,.057,'A、B、D 按种子取均值。C 按种子累计决策变化，独立世界仍为 40 个。D 正值表示删除后效用提高，随机对照每折取 32 组。',color=gray,size=10.5)
fig.text(.056,.026,'表示来自外部 GRU。未使用原生 K/V，未运行新世界闭环。',color=gray,size=10.5)
fig.savefig('E3_Rank.png',dpi=160)
