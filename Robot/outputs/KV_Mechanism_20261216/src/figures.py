import json,csv,sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'axes.edgecolor':'#bccad5','axes.labelcolor':'#243c52','axes.titleweight':'bold','axes.titlesize':10.5,'axes.titlepad':18,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'xtick.color':'#47617a','ytick.color':'#47617a','text.color':'#16314A','pdf.fonttype':42,'svg.fonttype':'none'})
teal,blue,orange,red,light='#008474','#235696','#DE8129','#BD4135','#e3ebef'
def read(p):return json.loads(Path(p).read_text())
def save(f,name):
 for suffix in ('png','svg','pdf'):f.savefig(name+'.'+suffix,dpi=200,bbox_inches='tight',pad_inches=.12)
 plt.close(f)
def g10():
 records=list(csv.DictReader(open('results/exit.csv')))
 a=read('results/exit.json')
 def col(k):return np.array([float(r[k]) for r in records])
 t=col('task')
 f,axs=plt.subplots(1,3,figsize=(10,3.05),gridspec_kw={'width_ratios':[1,1,1.1]})
 f.subplots_adjust(wspace=.4)
 for ax,k,title,c in zip(axs,['entropy','variance'],['A   Decision entropy','B   Position variance'],[blue,teal]):
    ax.set_title(title,loc='left')
    ax.grid(color=light,lw=.6,zorder=0)
    ax.set_axisbelow(True)
    ax.scatter(col(k),col('share_pool'),color=c,s=20,alpha=.77,linewidth=0)
    z=a['assoc'][k+'_share_pool']
    ax.text(.02,1.03,r'$\rho$ = %.3f   [%.3f, %.3f]'%(z['r'],*z['ci']),fontsize=8,transform=ax.transAxes)
    ax.set(xlim=(-.035,1.035),ylim=(-.035,1.035),xlabel='Off-path share before compression')
    for axis in [ax.xaxis,ax.yaxis]:
        axis.set_ticks([0,.25,.5,.75,1]);axis.set_major_formatter(PercentFormatter(1,0))
 axs[0].set_ylabel('Off-path share of KL')
 ax=axs[-1];ax.set_title('C   Selection sensitivity',loc='left')
 x=[a['choice']['gain']]+[r['gain'] for r in a['leave_one'].values()]
 keys=['All tasks']+['Drop %02d'%int(i) for i in a['leave_one']]
 ax.barh(np.arange(10),x,color=[blue]+[orange if s=='Drop 07' else '#91B6CC' for s in keys[1:]],height=.66)
 ax.set_yticks(range(10),keys);ax.invert_yaxis()
 for i,v in enumerate(x):ax.text(v+.004,i,f'{100*v:.1f}%',va='center',fontsize=7.5)
 ax.set_xlim(0,max(x)*1.23);ax.set_xlabel('Reduction in trajectory error');ax.xaxis.set_major_formatter(PercentFormatter(1,0))
 save(f,'branches')
def images():
 meta=read('scenes/manifest.json')
 f,axs=plt.subplots(2,4,figsize=(9.6,4.65))
 f.subplots_adjust(wspace=.05,hspace=.1)
 for col,j in enumerate([0,16,32,48]):
    r=meta['rows'][j]
    z=np.load('scenes/'+r['name']+'.npz')
    for v,ax in enumerate(axs[:,col]):
        ax.imshow(z['xy'[v]])
        boxes=[(r['background'][:2], '#ffffff')]
        if not v:boxes+=[(r['base'][1],'#FFBF43'),(r['base'][0],'#5bffde')]
        else:boxes+=[(r['target'][:2],'#969dae'),(r['target'][2:],'#5bffde')]
        for b,color in boxes:
            for i in b:ax.add_patch(Rectangle((i%16*14-.5,i//16*14-.5),14,14,fill=False,edgecolor=color,lw=1.3))
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
    axs[0,col].set_title(' / '.join(t[12:] for t in r['instructions']),fontsize=8.6,pad=6)
 axs[0,0].set_ylabel('Two instructions');axs[1,0].set_ylabel('Object A moved')
 save(f,'scenes_panel')
if __name__=='__main__':g10();images()
