"""Plot the measured paired effect and the unrestricted allocation control from archived outcomes."""
from pathlib import Path
import numpy as np,csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
p=Path(__file__).parent
tab=list(csv.DictReader(open(p/'frames.csv')))
def sample(key):return np.array([float(r[key])for r in tab]).reshape(64,2).mean(1)
ci={r['metric']:[float(r[h]) for h in ('mean','lo','hi')]for r in csv.DictReader(open(p/'intervals.csv'))}
ink='#172b40';teal='#087870';warm='#bb5129';gray='#546879'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,'axes.spines.top':False,'text.color':ink,'xtick.color':gray,'ytick.color':gray,'axes.edgecolor':'#a3b5bd','axes.labelcolor':ink,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,(a,b)=plt.subplots(1,2,figsize=(7.25,3.1),gridspec_kw={'width_ratios':[1.02,1]})
fig.subplots_adjust(left=.085,right=.972,bottom=.21,top=.79,wspace=.53)
x=sample('rho_add');y=sample('rho_full')
lim=(-.32,.94)
a.set(xlim=lim,ylim=lim)
a.set_title('A   Fixed K and V counts',loc='left',fontsize=10.5,fontweight='bold',pad=17)
a.text(0,1.036,'Eight K and eight V upgrades',transform=a.transAxes,color=gray,fontsize=8)
a.plot(lim,lim,color=gray,lw=1,ls=(0,(3,3)),zorder=1)
a.scatter(x,y,c=np.where(y>x,teal,warm),s=17,alpha=.86,edgecolor='white',linewidth=.38,zorder=3)
a.set_xticks([-.2,0,.2,.4,.6,.8]);a.set_yticks([-.2,0,.2,.4,.6,.8])
a.text(.97,.12,'49 of 64 pairs',color=teal,weight='bold',ha='right',transform=a.transAxes)
a.text(.97,.035,'above equality',color=teal,ha='right',transform=a.transAxes)
a.set_xlabel('Additive score, Spearman ρ');a.set_ylabel('Full score, Spearman ρ')
b.set_title('B   Flexible K and V counts',loc='left',fontsize=10.5,fontweight='bold',pad=17)
b.text(0,1.036,'Sixteen upgrades in total',transform=b.transAxes,color=gray,fontsize=8)
for j,(key,color)in enumerate([('free_add',gray),('free_full',teal),('all_K',ink)]):
    m,l,h=np.array(ci[key])*1000
    b.errorbar(m,2-j,xerr=[[m-l],[h-m]],fmt='o',markersize=5.5,capsize=3,lw=1.5,color=color)
    b.text(m,2-j+.16,f'{m:.2f}',ha='center',fontsize=8.5,color=color,fontweight='bold')
b.set_yticks([2,1,0],['Additive','Full','All K'])
b.set(xlim=(1,3.55),ylim=(-.45,2.6),xlabel='Packet KL (×10⁻³ nats, lower is better)')
b.set_xticks(np.arange(1.,3.51,.5))
b.tick_params(axis='y',length=0,pad=6)
for ax in (a,b):ax.grid(axis='both',color='#dce4e7',linewidth=.5,zorder=0);ax.set_axisbelow(True);ax.tick_params(labelsize=8.2)
for typ in ['pdf','png','svg']:fig.savefig(p/('cross_group.'+typ),dpi=185)
