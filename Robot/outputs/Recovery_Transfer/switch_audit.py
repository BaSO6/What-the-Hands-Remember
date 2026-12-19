"""Where can the proposed reader make a different decision? No estimator tuning.

The first section needs only the training split. The second uses OLD development
records or the 2 locked prediction bundles AFTER score release. Records the most
one could possibly gain by changing the choices that actually differ, even if
those changes were all beneficial. This bound is specific to two fixed policies.
"""
import json,sys
from pathlib import Path
import numpy as np
from action_model import pairs,conflict_weights,geometry,credit,D,G
from memory import read

def training():
    y=np.load('data/dev_y.npz')['y'].astype(float)
    r=geometry(read('data/dev.npz'))[-1]
    a,b=pairs(True)
    w=conflict_weights(y,r,a,b)
    change=y[:,a]!=y[:,b]
    assert not np.any(w[~change])
    rows={}
    for tag,s in [('position',D[a]!=D[b]),('profile',G[a]!=G[b]),('all',a!=b)]:
        on=change[:,s];v=w[:,s]
        rows[tag]={'edges':int(on.size),'decisive':int(on.sum()),'excluded':int((on&(v==0)).sum()),
                   'partial':int(((v>0)&(v<1)).sum()),'unit':int((v==1).sum()),
                   'retained_weight':round(float(v.sum()),6)}
    # Difference-of-utilities scores are conservative. Controlled path sums telescope.
    c=y[:,:,None]-y[:,None,:]
    pos,profile=credit(c)
    assert np.array_equal(c,pos+profile)
    return rows

def summarize(p,y,mask):
    j=np.flatnonzero(mask);a=p['W1I1A1'][j].astype(int)
    hit=y[j,a].astype(bool)
    result={}
    for name in ('original','sorted','W0I1A1','W1I0A1','W1I1A0','disagree_only','flat160','flat200'):
        b=p[name][j].astype(int)
        wins=y[j,b].astype(bool)
        change=a!=b
        inc=hit&~wins
        dec=~hit&wins
        assert np.all(~(inc|dec)|change)
        result[name]={'n':len(j),'action_change':int(change.sum()),
            'position_change':int((D[a]!=D[b]).sum()),'profile_change':int((G[a]!=G[b]).sum()),
            'position_and_profile':int(((D[a]!=D[b])&(G[a]!=G[b])).sum()),
            'gain':int(inc.sum()),'harm':int(dec.sum()),'neutral_switch':int((change&(hit==wins)).sum()),
            'max_pp_from_switches':round(100*float(change.mean()),5),
            'net_pp':round(100*(float(inc.mean())-float(dec.mean())),5)}
    # Independent of outcomes. A competitor b must bridge the direct score margin
    # with the difference of its two adjustments. Use the rowwise extrema.
    q=p['direct_scores'][j];u=p['primary_scores'][j];d=u-q
    margin=np.diff(np.sort(q,axis=1)[:,-2:],axis=1)[:,0]
    fixed=margin>np.ptp(d,axis=1)+1e-12
    assert np.all(q[fixed].argmax(1)==a[fixed])
    result['_frozen_top1_by_margin']=int(fixed.sum())
    return result

def collect(mode):
    if mode=='confirm':
        assert Path('RESULTS.sha256').is_file()
        src='predictions';tags=['indigo','ochre']
    elif mode=='legacy':
        src='predictions_dev';tags=['legacy']
    else:raise KeyError(mode)
    data=[dict(np.load(Path(src)/(t+'.npz'))) for t in tags]
    p={k:np.concatenate([d[k] for d in data]) for k in data[0]}
    y=np.concatenate([np.load('data/'+t+'_y.npz')['y'].astype(bool) for t in tags])
    x=np.concatenate([read('data/'+t+'.npz')[0] for t in tags])
    fail=~np.take_along_axis(y,x,axis=1).any(1)
    return {'train':training(),'all':summarize(p,y,np.ones(len(y),bool)),
            'failed':summarize(p,y,fail),'prior':summarize(p,y,~fail)}

if __name__=='__main__':
    mode=sys.argv[1]
    f=Path('development/switches_legacy.json' if mode=='legacy' else 'validation/switches.json')
    d=collect(mode)
    f.write_text(json.dumps(d,sort_keys=True,indent=2)+'\n')
    print(d['train'])
    for name in ('all','failed'):
        print(name,d[name]['_frozen_top1_by_margin'])
        for k,v in d[name].items():
            if not k.startswith('_'):
                print(k,*(v[t] for t in ('n','action_change','gain','harm','neutral_switch','max_pp_from_switches','net_pp')))
