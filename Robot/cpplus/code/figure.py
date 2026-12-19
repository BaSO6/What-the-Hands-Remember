import numpy as np,pandas as pd,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt,font_manager as fm
fonts=['/System/Library/Fonts/STHeiti Medium.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
for f in fonts:
 if Path(f).exists():fm.fontManager.addfont(f);face=fm.FontProperties(fname=f).get_name();break
else:face='Noto Sans CJK SC'
ink='#18314A';mut='#586E83';green='#007D71';red='#C34F30';blue='#3465A5';slate='#70889D';gold='#AF7900';grid='#D9E3EA'
matplotlib.rcParams.update({'font.family':['DejaVu Sans',face],'font.size':11,'text.color':ink,'axes.labelcolor':mut,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':grid,'axes.spines.left':False,'xtick.color':mut,'ytick.color':mut,'axes.labelpad':6})
s=pd.read_csv('results/SEED_MEANS.csv');u=s[s.scope=='all'].set_index('method').U
m=pd.read_csv('ALL_METHOD_COMPARISON.csv')
a=pd.read_csv('PER_WORLD_PREDICTIONS.csv')
fig=plt.figure(figsize=(14,9))
fig.text(.048,.945,'固定门控后，条件排序的收益取决于谁决定干预',size=22,weight='bold')
fig.text(.048,.901,'DEV-3.1    /    40 个已有仿真世界    /    整任务留出    /    3 个种子    /    普通历史读出    /    U = R − 2H',color=mut,size=12)
def panel(loc,title):
 ax=fig.add_axes(loc);ax.set_title(title,loc='left',pad=13,size=13.6,weight='bold')
 ax.grid(axis='y',color=grid,linewidth=.85);ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);return ax
ax=panel([.079,.575,.37,.218],'A    只换排序器，种子间的收益方向不同')
dat=m[(m.scope=='all')&m.method.isin(['A1.r4.A00','A1.r4.A01'])].pivot(index='seed',columns='method',values='U')
v=(dat.iloc[:,1]-dat.iloc[:,0]).tolist();v=v+[np.mean(v)]
ax.axhline(0,color=mut,lw=1);ax.set_ylim(-4.6,5.5);ax.set_yticks([-4,-2,0,2,4]);ax.set_ylabel('相对全局排序的 ΔU')
ax.set_xticks(range(4),['1729','2718','3141','均值'])
for i,j in enumerate(v):
 c=blue if i==3 else green if j>=0 else red
 ax.bar(i,j,color=c,width=.56);ax.text(i,j+(.38 if j>=0 else -.87),f'{j:+.2f}' if i==3 else f'{j:+.0f}',ha='center',color=c,weight='bold')
ax=panel([.565,.575,.386,.218],'B    使用更强的门控，排序增益不再稳定')
labels=['全局投影','单步 GRU','八步 GRU','当前 BCE','联合概率']
means=[u['A1.r4.'+t+'1']-u['A1.r4.'+t+'0'] for t in ['A0','GRU1z.','GRU8z.','BCEz.','Joint.']]
ax.set_xticks(range(5),labels);ax.set_ylabel('平均 ΔU');ax.axhline(0,color=mut,lw=1);ax.set_ylim(-.9,2.24);ax.set_xlim(-.45,4.48)
for i,j in enumerate(means):
 c=green if j>.01 else red if j<-.01 else slate
 ax.vlines(i,0,j,color=c,lw=3);ax.scatter(i,j,s=60,c=c,zorder=4)
 ax.text(i,j+(.16 if j>=0 else -.31),f'{j:+.2f}' if abs(j)>.01 else '0',ha='center',color=c,weight='bold')
ax=panel([.079,.176,.37,.23],'C    校准后避免了零阈值带来的 5 次误伤')
names=['A2.ref.BCEz','A2.Current.BCEz.uncal','A2.Current.BCEz.full']
sub=m[(m.scope=='all')&(m.seed==1729)].set_index('method').loc[names]
xx=np.arange(3)
for color,label,vals,ofs in [(green,'救援 R',sub.R,-.16),(red,'误伤 H',sub.H,.16)]:
 ax.bar(xx+ofs,vals,width=.29,label=label,color=color)
 for i,k in enumerate(vals):ax.text(i+ofs,k+.22,str(k),ha='center',color=color,weight='bold')
ax.set_ylim(0,8.4);ax.set_ylabel('世界数');ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=10)
ax.set_xticks(xx,[f'{lab}\nU = {v}' for lab,v in zip(['原 BCE 拒绝器','零阈值新增','内层校准'],sub.U)])
ax=panel([.565,.176,.386,.23],'D    等总秩对照中，双子空间没有持续领先')
ax.set_ylabel('平均总效用 U');ax.set_ylim(-10.3,3.75);ax.set_xticks(range(4),[2,4,8,24]);ax.set_xlabel('历史表示总秩');ax.axhline(0,color=mut,lw=1)
for code,l,c,marker in [('PCA','PCA',slate,'s'),('Cond','共享条件',blue,'o'),('Dual','双条件',red,'D'),('GlobalCond','全局门控 + 条件排序',green,'^')]:
 y=[u[f'A3.r{r}.{code}'] for r in [2,4,8,24]]
 ax.plot(range(4),y,lw=2,label=l,color=c,marker=marker,markersize=6)
ax.legend(ncol=2,loc='upper center',fontsize=9.5,frameon=False)
fig.add_artist(plt.Line2D([.05,.957],[.087,.087],lw=1,color=grid))
fig.text(.05,.052,'A、B 的投影秩为 4。C 以当前状态 BCE 的 −Z 拒绝器为参考。D 中原策略的总效用为 0。',size=10.5,color=mut)
fig.text(.05,.021,'以上数据来自同一批配对轨迹。没有新增闭环世界或合格的原生 K/V。',size=10.5,color=mut)
fig.savefig('CP_KVM_Results.png',dpi=160)
