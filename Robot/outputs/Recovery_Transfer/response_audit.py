"""Separate finite-design estimation and approximation error of the old inverse.

Labels are the SAME 13 measured responses as methods.observable_response,
evaluated on each branch, never the privileged true object pose. Additional
rendered histories are evaluation targets only. All diagnostics use old cases.
"""
from pathlib import Path
import csv,json
import numpy as np
from measure_responses import cases
from memory import read
from methods import ACTION_FEATURE,observable_response,response_estimate
from action_model import D,G,POS

FIELDS=['peak_image_lift','end_image_lift','drop_image_lift','end_image_horizontal','visible_fraction',
        'contact_mean','contact_min','contact_fraction','contact_peak','gap_min','gap_mean','motor_mean','motor_peak']

def responses(x):
    shape=x.shape[:-2]
    return np.stack([observable_response(u) for u in x.reshape(-1,10,11)]).reshape(*shape,-1)

def sums(r,s,w):
    return np.sum((((r-s)/w)**2),axis=0)

def dispersion(y,m):
    v=y[m].reshape(-1,3,5)[:,:,np.argsort(POS)].astype(int)
    rising=(np.diff(v,axis=2)>0).any(2)
    falling=(np.diff(v,axis=2)<0).any(2)
    internal=v.any((1,2))&~v[:,:,[0,4]].any((1,2))
    return dict(n=len(v),nonmonotone_in_at_least_one_profile=int((rising&falling).any(1).sum()),
                all_successes_interior=int(internal.sum()),
                nonzero_binary_interaction=int((np.diff(np.diff(v,axis=1),axis=2)!=0).any((1,2)).sum()))

def decompose(real,pred,sel,scale):
    # Affine = common lateral slope + three distinct profile intercepts.
    # Additive = arbitrary five position offsets + three profile intercepts.
    X=ACTION_FEATURE[sel]
    B=np.column_stack([np.eye(5)[np.arange(15)%5],np.eye(3)[G]])[sel]
    assert np.linalg.matrix_rank(X)==4 and np.linalg.matrix_rank(B)==(6 if sel.sum()==11 else 7)
    assert np.linalg.norm(X-B@np.linalg.lstsq(B,X,rcond=None)[0])<1e-9
    project=lambda A:A@np.linalg.lstsq(A,real[sel],rcond=None)[0]
    affine,additive=project(X),project(B)
    e=sums(real[sel],pred[sel],scale)
    est=sums(affine,pred[sel],scale)
    curvature=sums(additive,affine,scale)
    interaction=sums(real[sel],additive,scale)
    assert np.allclose(e,est+curvature+interaction,rtol=1e-7,atol=1e-9)
    return np.stack([e,est,curvature,interaction])

def fraction(e):
    T,H,C,I=e
    return dict(standardized_sse=round(float(T),6),finite_probe_fit_pct=round(float(H*100/T),5),
                nonaffine_position_pct=round(float(C*100/T),5),
                position_profile_interaction_pct=round(float(I*100/T),5),
                best_affine_residual_pct=round(float((C+I)*100/T),5))

def main():
    ids,missed=cases()
    a,x=read('data/legacy.npz')
    y=np.load('data/legacy_y.npz')['y'].astype(bool)
    z=np.load('audit/rendered112.npz')
    assert np.array_equal(z['ids'],ids) and np.array_equal(z['missed'],missed)
    assert np.array_equal(z['hashes'],np.load('branches/legacy.npz')['hashes'][ids])
    r=z['samples'].astype(float)
    assert r.shape==(112,15,10,11) and np.array_equal(r[np.arange(112)[:,None],a[ids]],x[ids])
    train=responses(read('data/dev.npz')[1])
    sd=np.std(train,axis=(0,1))
    good=sd>1e-8
    assert np.flatnonzero(~good).tolist()==[4]
    active=np.array(FIELDS)[good]
    sd=sd[good]
    true=responses(r)
    hist=responses(x[ids])
    assert np.array_equal(true[np.arange(len(ids))[:,None],a[ids]],hist)
    assert (true[:,:,4]==1).all()
    pred=np.stack([response_estimate(u,v)[:15*len(FIELDS)].reshape(15,-1) for u,v in zip(a[ids],hist)])
    b=pred.reshape(112,3,5,-1)[:,:,np.argsort(POS)]
    assert np.max(np.abs(np.diff(b,n=2,axis=2)))<1.e-9
    assert np.max(np.abs(np.diff(np.diff(b,axis=1),axis=2)))<1.e-9
    report={'cases':int(len(ids)),'rendered':int(len(ids)*15),'matched':int(len(ids)*4),
            'training_scale':{k:round(float(v),10) for k,v in zip(active,sd)}}
    rows=[]
    for which in ['untried','full']:
        errors=[]
        for j,i in enumerate(ids):
            sel=~np.isin(np.arange(15),a[i]) if which=='untried' else np.ones(15,bool)
            e=decompose(true[j][:,good],pred[j][:,good],sel,sd)
            errors.append(e)
            rows.append(dict(scope=which,scene=i//3,slot=i%3,missed=int(missed[j]),**fraction(e.sum(1))))
        errors=np.array(errors)
        out={}
        for grp,m in [('missed31',missed),('rescued81',~missed),('combined',np.ones(len(ids),bool))]:
            err=errors[m].sum(0)
            out[grp]=dict(**dispersion(y,ids[m]),
                unprobed_positions_only=int((~(y[ids[m],:,None]&(D[None,:,None]==D[a[ids[m]]][:,None,:])).any((1,2))).sum()),
                overall=fraction(err.sum(1)),
                channels={k:fraction(s) for k,s in zip(active,err.T)})
            print(which,grp,out[grp]['overall'])
        report[which]=out
    with open('audit/approximation112.csv','w',newline='') as f:
        wr=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(rows)
    Path('audit/approximation112.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':main()
