"""Offline illustration of the two post hoc diagnostics. Plotting is optional."""
import json, pathlib, os
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
import numpy as np
font=os.environ.get('CJK_FONT','/System/Library/Fonts/Hiragino Sans GB.ttc')
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':12})
R=pathlib.Path('extension')
f=json.loads((R/'oracle.json').read_text())
d=json.loads((R/'report.json').read_text())
navy='#132e43';blue='#175988';red='#b34527';green='#097667';light='#e6eaed'
fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5.55),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.066,bottom=.213,right=.968,top=.778,wspace=.30)
fig.text(.065,.91,'何时可以少看一半？',color=navy,fontsize=21,weight='bold')
fig.text(.066,.838,'三杯抓取  /  192 个留出初态  /  72 句后到指令  /  每次只读取一只杯子的偏移方向',color='#476175')
for a in ax,bx:
    a.spines[:].set_visible(False)
    a.set_axisbelow(True);a.grid(axis='y',color=light)
    a.tick_params(length=0,colors=navy,pad=5)
X,Y=np.array(f['frontier']).T
ax.plot(X,100*Y,color=blue,lw=2.6)
u=f['comparisons']['gemma']['fit_prompt']
x=u['half']; y=u['target']*100; z=u['ceiling']*100
ax.set(xlim=(.300,.478),ylim=(93,98.9),xticks=[.30,.34,.38,.42,.46])
ax.set_xlabel('每题平均局部读取次数',labelpad=9,color=navy)
ax.set_ylabel('Gemma 任务成功率（%）',color=navy)
ax.axvline(x,linestyle=':',color='#7a919f',lw=1.3)
ax.plot([x,x],[y,z],color=red,lw=1.7)
ax.scatter([x],[y],s=82,marker='X',color=red,zorder=4)
ax.scatter([x],[z],s=65,color=blue,zorder=4)
ax.text(x-.005,y+.35,'减半目标 96.67%',ha='right',color=red)
ax.text(x+.005,z-.42,'上限 96.21%',color=blue)
ax.text(.304,98.15,'曲线给出已知正确规则和各分支结果时的上限',color=blue,fontsize=11)
t=d['gemma']['summary']['fit_budget']
ax.scatter([t['reads']],[100*t['success']],s=73,color=green)
ax.text(t['reads']+.005,100*t['success']-.05,'实测 93.45%',color=green)
labels=['共享校准的变化','增加预算限制的变化','合计变化']
ix=np.arange(3)
bx.axhline(0,color='#869dad',lw=1)
for i,m in enumerate(('gemma','qwen')):
    r=f['decomposition'][m];v=np.array([r['language_pp'],r['observation_pp']]);v=np.r_[v,v.sum()]
    c=[blue,green][i]
    bs=bx.bar(ix+(i-.5)*.348,v,width=.32,color=c,label=['Gemma','Qwen'][i])
    bx.bar_label(bs,fmt='%+.2f',color=c,fontsize=11,padding=4)
bx.set(xticks=ix,xticklabels=labels,ylim=(-4.3,4.6))
bx.set_ylabel('成功率变化（百分点）',color=navy)
bx.tick_params(axis='x',labelsize=11)
bx.legend(loc='upper right',ncol=2,frameon=False,fontsize=11)
fig.text(.066,.04,'左图仅放大同校准强提示附近的预算范围。右图先给原强提示共享校准，再切换到预算策略，按此顺序分解差异。',fontsize=11,color='#476175')
fig.savefig(R/'budget.png',dpi=155,facecolor='white')
