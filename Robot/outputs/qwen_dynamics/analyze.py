import numpy as np,pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parent/'results'
old=pd.read_csv(r.parent/'design/previous.csv')
ix=np.random.default_rng(991).integers(0,32,(5000,32))
summ=[];tr=[];fd=[];exact=[];profile=[];verify=[];signs=[];integrals=[]
def stat(name,f,v):
    z=f[['seed','k','j']].copy()
    z['x']=np.asarray(v,float)
    u=z.groupby('k').x.mean().to_numpy()
    assert len(u)==32 and np.isfinite(u).all()
    l,h=np.quantile(u[ix].mean(1),[.025,.975])
    summ.append(dict(panel=t,measure=name,mean=u.mean(),lo=l,hi=h,seed1=z[z.seed==7219].x.mean(),seed2=z[z.seed==7220].x.mean(),positive_sources=sum(u>0)))
def get(n):return pd.read_csv(r/f'{n}_{t}.csv')
def check(n,vals,tol):
    v=np.max(np.abs(np.asarray(vals)))
    verify.append(dict(panel=t,name=n,max_abs=v,tol=tol))
    assert v<tol,(n,v)
for t,prior in zip('ABC',['test','new',None]):
    off=lambda x:x.query('k!=j').sort_values(['seed','k','j']).reset_index(drop=True)
    opt=get('optimizer')
    b=off(get('blocks'))
    base=off(opt.query('opt=="adam" and cycle==0 and rot==0'))
    cycle=off(opt.query('opt=="adam" and cycle==1'))
    sgd=off(opt.query('opt=="sgd" and cycle==0 and rot==0'))
    sgdr=off(opt.query('opt=="sgd" and cycle==0 and rot==1'))
    rot=off(opt.query('opt=="adam" and cycle==0 and rot==1'))
    check('factor',opt.factor_err,1e-10)
    check('sgd_rotation',sgd.adjusted-sgdr.adjusted,1e-10)
    check('pooled_rotation',b.all0-b.all1,1e-10)
    check('base_adam_vs_stock',b.base0-base.adjusted,1e-10)
    check('rot_adam_vs_stock',b.base1-rot.adjusted,1e-10)
    check('activation_constraint',get('activation').geometry_error,1e-10)
    for variant in ['base','early','late','all']:
        x=b[variant+'0'];y=b[variant+'1']
        stat('rotation_flip_'+variant,b,x*y<0);stat('rotation_distance_'+variant,b,abs(y-x))
        for c in (0.,.001,.005,.01):
            m=(x.abs()>c)&(y.abs()>c)
            signs.append(dict(panel=t,variant=variant,threshold=c,n=sum(m),flips=sum(m&(x*y<0)),rate=np.mean((x*y)[m]<0)))
    for nm,z in [('sgd',sgd),('adam',base),('rot',rot),('cycle',cycle)]:
        for s,v in [('gradient_first',z.grad*z.step1>0),('gradient_final',z.grad*z.adjusted>0),
                    ('update_first',z.update_projection*z.step1>0),('flip_first_final',z.step1*z.adjusted<0),
                    ('positive',z.adjusted>0),('strength',abs(z.adjusted)),('cycle_or_rotation_flip',z.adjusted*base.adjusted<0)]:
            stat(nm+'_'+s,z,v)
    stat('cancellation',base,1-base.factor.abs()/base.gross)
    stat('cycle_gradient_flip',base,cycle.grad*base.grad<0)
    stat('cycle_gradient_agreement',base,(cycle.grad*base.grad<0)==(cycle.adjusted*base.adjusted<0))
    sch=b[['s'+str(i) for i in range(1,17)]].to_numpy()
    dy=np.diff(sch,axis=1,prepend=0)
    stat('mixed_increments',b,(dy.min(1)<0)&(dy.max(1)>0))
    act=off(get('activation'))
    ag={mode:act[act['mode']==mode].reset_index(drop=True) for mode in ['intact','zero','sham','reflect','half']}
    check('intact_equal',base.adjusted-ag['intact'].effect,1e-10)
    for mode,u in ag.items():
        stat(mode+'_strength',u,u.strength)
        stat(mode+'_flip',u,u.effect*ag['intact'].effect<0)
        stat(mode+'_true_abs',u,u.effect.abs())
    stat('removed_minus_sham',base,ag['zero'].strength-ag['sham'].strength)
    stat('flip_delta',base,(ag['zero'].effect*base.adjusted<0).astype(float)-(ag['sham'].effect*base.adjusted<0).astype(float))
    stat('removed_minus_intact',base,ag['zero'].strength-ag['intact'].strength)
    traj=off(get('trajectory'))
    orig=traj.query('step==16 and mode=="base"').reset_index(drop=True)
    check('stock',traj.stock_error.dropna(),1e-9)
    if prior:
        for bal in [0,1]:
            m='adjusted' if bal else 'raw'
            ref=off(old[(old.split==prior)&(old.bal==bal)&(old.measure==m)])
            check('prior_y'+str(bal),(base.adjusted if bal else orig.y)-ref.y,1e-9)
            if not bal:check('prior_tangent',orig.fb-ref.fb_finite,1e-8)
    feed=off(get('feedback'))
    check('branches',feed.color+feed.icon-orig.fb,1e-8)
    check('ordered_actual',feed.actual_color+feed.actual_icon-orig.y,1e-9)
    check('same_neutral',feed[['neutral_err1','neutral_err11']],1e-9)
    stat('branch_opposed_ad',feed,feed.color*feed.icon<0)
    stat('branch_opposed_actual',feed,feed.actual_color*feed.actual_icon<0)
    def metric(label,s,v,y):
        tr.append(dict(panel=t,mode=label,step=s,emp=abs(y).mean(),pred=abs(v).mean(),
                ratio=abs(v).sum()/abs(y).sum(),mae=abs(v-y).mean(),relative_mae=abs(v-y).sum()/abs(y).sum(),
                hit=np.mean(v*y>0),r=np.corrcoef(v,y)[0,1],max_err=abs(v-y).max()))
    for (label,s),f in traj.groupby(['mode','step']):
        metric(label,s,f.fb,f.y)
        if s==16:
            stat(label+'_excess',f,abs(f.fb)-abs(f.y))
            stat(label+'_mae_minus_zero',f,abs(f.fb-f.y)-abs(f.y))
    for s in [1,11]:metric('freeze'+str(s),16,feed['fb_freeze'+str(s)],feed['y_freeze'+str(s)])
    for j in ['color','icon']:metric(j,16,feed[j],feed['actual_'+j])
    z=orig
    for a,c in [('fb','lin_replay'),('lin_replay','lin_ab'),('lin_ab','lin_W'),('lin_W','y'),('fb','lin_ab'),('fb','y')]:
        stat('project_'+a+'_'+c,z,np.sign(z.fb)*(z[a]-z[c]))
        stat('abs_'+a+'_'+c,z,abs(z[a]-z[c]))
    path=[np.load(r/f'path_{t}_{seed}.npz') for seed in (7219,7220)]
    grid=path[0]['nodes']
    arr=np.stack([f['path'] for f in path]).transpose(2,3,0,1,4).reshape(len(grid),2,2,-1)[:,:,:,~np.eye(32,dtype=bool).ravel()].reshape(len(grid),2,-1)
    check('local_joint',arr[0,1]-z.fb,1e-8)
    check('path_end',arr[4,0]-arr[0,0]-z.y,1e-9)
    for idx,(order,l,w) in enumerate(grid):
        g=arr[idx,1];y=arr[idx,0]-arr[0,0]
        profile.append(dict(panel=t,order=int(order),dose=l,weight=w,projected=(g*np.sign(arr[0,1])).mean(),slope=abs(g).mean(),
                        empirical=abs(y).mean(),mae=abs(y-l*arr[0,1]).mean(),change_direction=np.mean(g*arr[0,1]<0)))
    fi=z[['panel','seed','k','j','fb','y']].copy()
    for order in (8,16):
        take=grid[:,0]==order
        val=(arr[take,1]*grid[take,2:3]).sum(0)
        metric('integral'+str(order),16,val,z.y)
        fi['int'+str(order)]=val
    integrals.append(fi)
    for (mode,s,own),g in get('choices').assign(own=lambda f:f.k==f.j).groupby(['mode','step','own']):
        a=g.arm0==g.truth;c=g.arm1==g.truth
        stat(f'{mode}_{s}_{own}_gain_pp',g,100*(c.astype(float)-a.astype(float)))
        exact.append(dict(panel=t,mode=mode,step=s,own=own,base=np.mean(g.base==g.truth),arm0=a.mean(),arm1=c.mean(),
                          gain_pp=100*(c.mean()-a.mean()),corrected=sum(c&~a),lost=sum(~c&a),n=len(g)))
    for l,f in get('fd').groupby('dose'):
        fd.append(dict(panel=t,dose=l,mae=f.abs_err.mean(),max_error=f.abs_err.max(),max_scaled=(f.abs_err/(1+f.ad.abs())).max()))
for name,rr in [('summaries',summ),('dynamics',tr),('checks',verify),('fd_summary',fd),('profile',profile),('accuracy',exact),('flip_threshold',signs)]:
    pd.DataFrame(rr).to_csv(r/(name+'.csv'),index=False)
pd.concat(integrals).to_csv(r/'integrals.csv',index=False)
print('Contrasts, path and reproduction checks passed.')
