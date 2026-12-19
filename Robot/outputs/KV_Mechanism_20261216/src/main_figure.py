from figures import *
d=read('results/pairs.json')
z=read('results/quant.json')
e=read('results/dose.json')
def draw(ax,labels,items,colors,mode='plain',scale=1.,base=0):
 y=np.arange(len(labels))
 if mode=='rel':
    values=[scale*v['relative'] for v in items]
 else:
    values=[scale*v['mean'] for v in items]
 lo,hi=scale*np.array([v['ci'] for v in items]).T
 if mode!='kl':ax.axvline(base,color='#b0bdcb',lw=1)
 ax.grid(axis='x',color=light,linewidth=.6)
 ax.set_axisbelow(True)
 for j in y:
    ax.plot([lo[j],hi[j]],[j,j],lw=2.1,color=colors[j],solid_capstyle='round')
    ax.plot(values[j],j,'o',color=colors[j],ms=6,markeredgecolor='white',markeredgewidth=.7)
 ax.set_yticks(y,labels);ax.set_ylim(len(y)-.55,-.5)
 ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
f,axs=plt.subplots(1,3,figsize=(11.7,3.05),gridspec_kw={'width_ratios':[.96,1,1.05]})
f.subplots_adjust(wspace=.88)
a,b,c=axs
a.set_title('A   Goal selectivity',loc='left')
draw(a,['All layers','Common history','Last layer','Common history'],[d[k]['log_contrast'] for k in ['goal_all_own','goal_all_shared','goal_last_own','goal_last_shared']],[blue,teal,blue,teal])
a.set_xlabel('Log sensitivity ratio');a.set_xlim(-.32,.45);a.axhline(1.5,color=light)
b.set_title('B   Donor transfer',loc='left')
m=d['move_all_kl']
draw(b,['Target','Background','Random','Target','Background','Random'],[m[k] for k in ['target','background','random']]+[e[k] for k in ['target','bg','random']],[blue]*3+[orange]*3,'rel',100)
b.axhline(2.5,color=light);b.set_xlabel('Reduction in donor KL (%)')
c.set_title('C   Packet error',loc='left')
draw(c,['All K upgraded','Joint','Diagonal','Single path','Shuffled','Paired frame','Attention'],[z[k]['kl'] for k in ['norm','joint','diagonal','greedy','shuffle','other','attention']],[orange,blue]+['#5B859D']*5,'kl',1000)
c.set_xlim(left=0);c.set_xlabel('KL (×10⁻³)')
for ax,s in [(a,'Own vs. shared prefixes'),(b,'Original (top) vs. matched norm'),(c,'Equal bytes, lower is better')]:
 ax.text(0,1.02,s,fontsize=8,color='#4f6476',transform=ax.transAxes)
save(f,'mechanisms')
