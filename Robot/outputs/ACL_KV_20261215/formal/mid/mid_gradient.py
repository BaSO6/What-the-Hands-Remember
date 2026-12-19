"""Explanatory decomposition after evaluation. The simulator oracle is never an input to a deployed estimator."""
from stats import *
from probe_rule import sensitivity,corrected
from active import predict
root=P/'zarchive/mid'
out=Path('../../outputs/ACL_KV_20261215/formal/mid')
def table(name,rows):
    with (out/(name+'.csv')).open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    fn=fit('fit2');rows=[]
    for uid in probes:
        f=uid+'.npz';a=load(root/'panel'/f);b=load(root/'response'/f)
        q=events(np.stack([a['base'],*a['p'][:9]]))[1]
        d=q[1:]-q[0];cmd=a['commands'];prior=fn(cmd);truth=b['x']
        y,g=sensitivity(d,prior);actual=norm(truth,d)
        order=np.argsort(y);best,j=order[:2];goal=actual.argmin()
        h=g-g[best]
        jac=(h/np.maximum((y-y.min()+.15*y)[:,None,None,None],1e-15)).reshape(9,96,-1)
        v=np.linalg.norm(jac,axis=-1).sum(0);w=np.linalg.norm(g[best].reshape(96,-1),axis=-1)
        rec={r['acquisition']:r for r in csv.DictReader(open(root/'selected'/(uid+'.csv')))if r['pool']=='original' and r['budget']=='8' and r['inference']=='fit_idw_1'}
        row=dict(uid=uid,oracle=goal,first=best,second=j,gap=y[j]-y[best],prior_regret=actual[best]-actual.min())
        sets=[]
        for key,pfx in [('TopScoreGradient','lead'),('Difference0.15','gap')]:
            r=rec[key];ix=np.fromstring(r['requested'],dtype=int,sep=' ');sets.append(set(ix))
            seen=truth[ix]
            est=corrected(cmd,prior,ix,seen);loss=norm(est,d)
            assert loss.argmin()==int(r['pick'])
            row[pfx+'_regret']=actual[loss.argmin()]-actual.min()
            row[pfx+'_mass']=w[ix].sum()/w.sum()
            row[pfx+'_contrast']=v[ix].sum()/v.sum()
            row[pfx+'_radius']=np.abs(np.ptp(cmd[ix],axis=0)>1e-8).sum()
            row[pfx+'_rank']=np.linalg.matrix_rank(cmd[ix]-cmd[ix[0]])
            row[pfx+'_grip']=int(np.ptp(cmd[ix,-1])>0)
            row[pfx+'_gap_error']=abs((loss[j]-loss[best])-(actual[j]-actual[best]))
            if key=='TopScoreGradient':
                alt=predict(cmd,d,prior,ix,seen)
                for name in ['action_linear_0.01','action_rbf_1.0']:
                    score=norm(alt[name],d)
                    row[name+'_regret']=actual[score.argmin()]-actual.min()
                    row[name+'_gap_error']=abs((score[j]-score[best])-(actual[j]-actual[best]))
        row['shared']=len(sets[0]&sets[1])
        rows.append(row)
    table('gradients',rows)
    data=[]
    for code,ls in [('all',rows),('leader_loss',[r for r in rows if r['lead_regret']>r['gap_regret']]),('leader_gain',[r for r in rows if r['lead_regret']<r['gap_regret']])]:
        z=dict(group=code,n=len(ls))
        for k in list(rows[0])[4:]:z[k]=np.mean([r[k] for r in ls])
        data.append(z)
    table('gradient_groups',data)
    print(max(rows,key=lambda v:v['lead_regret']))
if __name__=='__main__':run()
