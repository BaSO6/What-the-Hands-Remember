"""Locked paired analysis. Run only after predictions for both cohorts are recorded."""
from pathlib import Path
import json,csv,sys,itertools,math
import numpy as np
from memory import digest,read
plan=json.loads(Path('plan.json').read_text())
MAIN=plan['main'];BASE=plan['baseline']

def archive_names(p):
    return [k for k in p if p[k].ndim==1 and k not in ('instruction_id','sealed_sha256')]

def read_block(block,pdir):
    name,n,seed=block
    acts,x=read('data/'+name+'.npz')
    ig=np.load('data/'+name+'.npz')['sha256']
    p=dict(np.load(Path(pdir)/(name+'.npz'),allow_pickle=False))
    truth=dict(np.load('data/'+name+'_y.npz',allow_pickle=False))
    assert np.array_equal(ig,p['sealed_sha256']) and len(set(ig))==len(ig)==n
    assert int(truth['seed'])==seed
    assert len(set(truth['checkpoint']))==n
    y=truth['y'].astype(bool)
    assert len(acts)==n*3 and y.shape==(n*3,15)
    assert (p['instruction_id']==np.array([(i//3*7+i%3*5)%12 for i in range(n*3)])).all()
    assert np.array_equal(p['primary_scores'].argmax(1),p[MAIN])
    assert np.array_equal(p['base_scores'].argmax(1),p[BASE])
    assert np.array_equal(p['direct_scores'].argmax(1),p['flat160'])
    assert all(p[k].shape==(n*3,) and np.isin(p[k],range(15)).all() for k in archive_names(p))
    return acts,y,truth,p

def cohorts(records):
    a=np.concatenate([r[0] for r in records])
    y=np.concatenate([r[1] for r in records])
    p={k:np.concatenate([r[3][k] for r in records]) for k in records[0][3]}
    i=np.arange(len(y))
    wins={k:y[i,p[k]].astype(float) for k in archive_names(p)}
    wins['oracle']=y.any(1).astype(float)
    fail=~np.take_along_axis(y,a,axis=1).any(1)
    slips=np.concatenate([r[2]['slips'] for r in records])
    masks=dict(all=np.ones(len(y),bool),failed=fail,prior=~fail,
               failed_solvable=fail&y.any(1),slip=slips>0)
    return a,y,p,wins,masks

def rounded(v):return round(float(v),6)

def summarize(wins,masks):
    ref=wins[MAIN].astype(bool)
    out={}
    for s,mask in masks.items():
        n=int(mask.sum())
        out[s]=dict(n=n)
        if not n:continue
        for tag,vec in wins.items():
            ok=vec.astype(bool)
            hits=int((ok&mask).sum())
            gains=int((ref&~ok&mask).sum())
            harms=int((ok&~ref&mask).sum())
            out[s][tag]=dict(success=hits,rate_pct=rounded(100*hits/n),
                   main_rescues=gains,main_harms=harms,main_minus_pp=rounded((gains-harms)*100/n))
    return out

def marginal(wins):
    vals={}
    for k,axis in enumerate('WIA'):
        tot=0.
        for order in itertools.permutations(range(3)):
            pref=order[:order.index(k)]
            state=[int(j in pref) for j in range(3)]
            b=wins['W%dI%dA%d'%tuple(state)]
            state[k]=1
            a=wins['W%dI%dA%d'%tuple(state)]
            tot=tot+(a-b)/6
        vals['phi_'+axis]=tot
    assert np.allclose(sum(vals.values()),wins[MAIN]-wins['W0I0A0'])
    return vals

def boot(wins,masks,sizes,reps):
    # Resample scenes with replacement within each independent cohort.
    # Denominators for subgroups vary with every replicate.
    deltas={k:wins[MAIN]-v for k,v in wins.items()}
    deltas.update(marginal(wins))
    rng=np.random.default_rng(plan['bootstrap_seed'])
    cols=list(deltas)
    masks={s:masks[s] for s in ('all','failed','prior')}
    mats=[];l=len(cols)+1
    for mask in masks.values():
        V=np.column_stack([mask]+[deltas[c]*mask for c in cols])
        mats.append(V.reshape(sum(sizes),3,l).sum(1))
    M=np.hstack(mats)
    sims=np.zeros((reps,M.shape[1]))
    for j in range(0,reps,128):
        n=min(128,reps-j)
        first=0
        for size in sizes:
            draw=rng.integers(size,size=(n,size))
            d=draw+size*np.arange(n)[:,None]
            counts=np.bincount(d.ravel(),minlength=n*size).reshape(n,size)
            sims[j:j+n]+=counts@M[first:first+size]
            first+=size
    out={}
    for s,mask in masks.items():
        off=list(masks).index(s)*l
        den=sims[:,off]
        assert den.min()>0
        ratios=100*sims[:,off+1:off+l]/den[:,None]
        out[s]={}
        for j,c in enumerate(cols):
            p=100*deltas[c][mask].mean()
            v=ratios[:,j]
            q=np.quantile(v,[.025,.975],method='linear')
            row=dict(pp=rounded(p),ci95=list(map(rounded,q)))
            primary=s in plan['primary_masks'] and c==BASE
            secondary=s=='all' and c in plan['secondary']
            if primary or secondary:
                a=plan['alpha_primary']/len(plan['primary_masks']) if primary else plan['alpha_secondary']/len(plan['secondary'])
                low=np.quantile(v,a,method='linear')
                row.update(adjusted_lower=rounded(low),lower_positive=bool(low>0))
                if primary:
                    row.update(pass_point_and_positive=bool(p+1.e-12>=plan['target_pp'] and low>0),
                               lower_at_least_target=bool(low+1.e-12>=plan['target_pp']))
            out[s][c]=row
    return out

def factor_rows(y,u,v):
    i=np.arange(len(y))
    u=u.astype(int);v=v.astype(int)
    x=u//5*5+v%5
    z=v//5*5+u%5
    Y=y.astype(float)
    pos=.5*(Y[i,u]-Y[i,x]+Y[i,z]-Y[i,v])
    grip=.5*(Y[i,u]-Y[i,z]+Y[i,x]-Y[i,v])
    assert np.array_equal(pos+grip,Y[i,u]-Y[i,v])
    return pos,grip

def mechanism(y,p,wins,masks):
    u,v=p[MAIN],p[BASE];i=np.arange(len(u))
    pos,grip=factor_rows(y,u,v)
    def counterfactual(src,mask):
        # From an observed failed action, is another profile/position alone enough?
        same_pos=(np.arange(15)[None,:]%5==src[:,None]%5)
        same_grip=(np.arange(15)[None,:]//5==src[:,None]//5)
        g=(same_pos&y).any(1)
        d=(same_grip&y).any(1)
        assert (y[mask].any(1)).all() and not y[i,src][mask].any()
        return dict(n=int(mask.sum()),position_only=int((mask&d&~g).sum()),
            profile_only=int((mask&~d&g).sum()),either=int((mask&d&g).sum()),both_needed=int((mask&~d&~g).sum()))
    out={}
    for s in ['all','failed','prior']:
        mask=masks[s]; b=wins[BASE].astype(bool);f=wins[MAIN].astype(bool)
        e=p['credit']
        gains=mask&~b&f;harms=mask&b&~f
        changed=mask&(u!=v)
        BOTH=changed&(u%5!=v%5)&(u//5!=v//5)
        unique=BOTH&(abs(pos)!=abs(grip))&(b!=f)
        hit=unique&((abs(e[:,0])>abs(e[:,1]))==(abs(pos)>abs(grip)))&(abs(e[:,0])!=abs(e[:,1]))
        perm=p['base_perms']
        out[s]=dict(choices_changed=int(changed.sum()),gain_position=float(pos[gains].sum()),
          gain_profile=float(grip[gains].sum()),harm_position=-float(pos[harms].sum()),
          harm_profile=-float(grip[harms].sum()),both_controls_changed=int(BOTH.sum()),
          unique_cause_when_changing_both=int(unique.sum()),credit_dominance_correct=int(hit.sum()),
          baseline_missed=counterfactual(v,mask&~b&y.any(1)),main_missed=counterfactual(u,mask&~f&y.any(1)),
          baseline_permutation_action_changed=int((mask&(perm!=v[:,None]).any(1)).sum()),
          baseline_permutation_win_changed=int((mask&(y[i[:,None],perm]!=b[:,None]).any(1)).sum()))
    return out

def run(dry=False):
    blocks=[plan['excluded'][0]] if dry else plan['blocks']
    pdir='predictions_dev' if dry else 'predictions'
    root=Path('dry_check' if dry else 'results')
    root.mkdir(exist_ok=True)
    checks=set();payload=set();assets=set()
    for code,n,seed in [plan['train']]+([] if dry else plan['excluded'])+blocks:
        tr=np.load(f'data/{code}_y.npz')
        assert int(tr['seed'])==seed
        h=set(tr['checkpoint']);p=set(np.load(f'data/{code}.npz')['sha256'])
        assert len(p)==len(h)==n and not (checks&h or payload&p)
        assets.add(str(tr['assets']))
        checks|=h;payload|=p
    assert len(assets)==1,'different simulation assets'
    rec=[read_block(b,pdir) for b in blocks]
    if not dry:
        assert len(set(int(r[2]['seed']) for r in rec))==len(rec)
    a,y,p,w,m=cohorts(rec)
    summary=summarize(w,m)
    per={block[0]:summarize(*cohorts([d])[3:]) for block,d in zip(blocks,rec)}
    ci=boot(w,m,[b[1] for b in blocks],1000 if dry else plan['reps'])
    main_rows=[ci[s][BASE] for s in plan['primary_masks']]
    gate=dict(dry=dry,point_and_positive=all(r['pass_point_and_positive'] for r in main_rows),
          lower_at_least_five=all(r['lower_at_least_target'] for r in main_rows),
          component_lower_positive={v:ci['all'][v]['lower_positive'] for v in plan['secondary']})
    for filename,d in [('counts',summary),('by_block',per),('intervals',ci),('mechanism',mechanism(y,p,w,m)),('gate',gate)]:
        (root/(filename+'.json')).write_text(json.dumps(d,indent=2,sort_keys=True)+'\n')
    pos,grip=factor_rows(y,p[MAIN],p[BASE])
    with open(root/'paired.csv','w',newline='') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow(['block','scene','slot','all_failed','tried','successful','base','new','base_win','new_win',
            'position_effect','profile_effect','pred_position_contrast','pred_profile_contrast','no_W','no_I','no_A','flat200'])
        j=0
        for code,n,seed in blocks:
            for k in range(3*n):
                wr.writerow([code,k//3,k%3,int(m['failed'][j]),' '.join(map(str,a[j])),
                    ' '.join(map(str,np.flatnonzero(y[j]))),p[BASE][j],p[MAIN][j],int(w[BASE][j]),int(w[MAIN][j]),
                    pos[j],grip[j],*map(rounded,p['credit'][j]),*[p[c][j] for c in plan['secondary'][:4]]])
                j+=1
    print(json.dumps(main_rows,indent=1))
    print(json.dumps(gate))
if __name__=='__main__':
    assert sys.argv[1:] in [[],['--dry']]
    run(bool(sys.argv[1:]))
