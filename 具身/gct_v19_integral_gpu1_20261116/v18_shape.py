#!/usr/bin/env python3
"""V18 finite-response shape selection, CPU-only and deterministic.

This module does NOT assert that action-space proxies equal long-horizon task value.
"""
import math
import numpy as np


def vec(x):
    a=np.asarray(x,dtype=np.float64)
    if a.shape!=(7,) or not np.isfinite(a).all():raise ValueError('BAD_ACTION_7D')
    return a


def geometry_unit(geo):
    e=np.asarray(geo['eef'],float);tar=np.asarray(geo['target'],float);goal=np.asarray(geo['goal'],float)
    # V17 stage heuristic, intentionally not described as an oracle.
    # Merely being close to the bowl does not mean it has been lifted or grasped.
    stage='transport' if (float(tar[2]-goal[2])>.03 and float(geo['eef_target_dist'])<.095) else 'reach'
    target=goal if stage=='transport' else tar
    d=target-e
    norm=float(np.linalg.norm(d))
    return d/max(norm,1e-8),stage


def progress(a,base,unit,lambda_action=.12):
    a=vec(a);base=vec(base);u=np.asarray(unit,float)
    da=a[:3]-base[:3]
    return float(u@da-lambda_action*(da@da)-.025*np.linalg.norm(a[3:6]-base[3:6])-.05*abs(a[6]-base[6]))


def chord(base,plus,minus):
    b=vec(base);p=vec(plus);m=vec(minus)
    return (p-m)/2,(p+m)/2-b


def cos(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    return float(a@b/max(1e-12,np.linalg.norm(a)*np.linalg.norm(b)))


def soft_from_logits(logits,levels):
    lg=np.asarray(logits,float)
    levels=np.asarray(levels,float)
    if lg.shape!=(7,256) or levels.shape!=(7,256):raise ValueError(f'BAD_LOGITS_SOFT {lg.shape} {levels.shape}')
    x=lg-np.max(lg,axis=-1,keepdims=True)
    p=np.exp(np.clip(x,-120,0));p/=p.sum(-1,keepdims=True)
    return np.sum(p*levels,axis=1)


def build_shape_summary(scan,base_action,base_soft,unit):
    """Find symmetric + / - responses and quantify finite-scale odd/even."""
    groups={}
    for item in scan:
        if item.get('error'):continue
        key=(item['layer'],item['axis'],round(float(item['alpha']),7))
        groups.setdefault(key,{})[int(item['sign'])]=item
    shape={}
    for key,v in groups.items():
        if 1 not in v or -1 not in v:continue
        o,e=chord(base_action,v[1]['action'],v[-1]['action'])
        os,es=chord(base_soft,v[1]['soft_action'],v[-1]['soft_action'])
        shape[key]={'layer':key[0],'axis':key[1],'alpha':key[2],
            'hard_odd_norm':float(np.linalg.norm(o)),'hard_even_norm':float(np.linalg.norm(e)),
            'hard_even_odd_cos':cos(o,e),'soft_odd_norm':float(np.linalg.norm(os)),
            'soft_even_norm':float(np.linalg.norm(es)),'soft_even_odd_cos':cos(os,es),
            'hard_proxy_plus':progress(v[1]['action'],base_action,unit),
            'hard_proxy_minus':progress(v[-1]['action'],base_action,unit),
            'soft_proxy_plus':progress(v[1]['soft_action'],base_soft,unit),
            'soft_proxy_minus':progress(v[-1]['soft_action'],base_soft,unit)}
    # Stable orientation across neighboring doses; penalty only, not a theorem about curvature.
    byaxis={}
    for k,rec in sorted(shape.items(),key=lambda x:x[0][2]):byaxis.setdefault(k[:2],[]).append((k,rec))
    for pairs in byaxis.values():
        for idx,(k,rec) in enumerate(pairs):
            if idx==0:rec['scale_consistency']=1.;continue
            older_key,older_rec=pairs[idx-1]
            d0=groups[older_key];d1=groups[k]
            prev=(vec(d0[1]['soft_action'])-vec(d0[-1]['soft_action']))/2
            now=(vec(d1[1]['soft_action'])-vec(d1[-1]['soft_action']))/2
            rec['scale_consistency']=cos(prev,now) if np.linalg.norm(prev)>1e-6 and np.linalg.norm(now)>1e-6 else 0.
    return shape


def select(scan,base_action,base_soft,unit,min_gain=.005):
    """Predeclared policy: hard-action progress must be positive; soft corroboration + scale agreement.

    The score is a *local control proxy*, not final success probability.
    Abstain when no candidate genuinely changes the discrete action.
    """
    b=vec(base_action)
    shape=build_shape_summary(scan,b,base_soft,unit)
    candidate=[]
    for rec in scan:
        if rec.get('error'):continue
        a=vec(rec['action']);diff=float(np.linalg.norm(a-b))
        if diff<=1e-10:continue
        hard=progress(a,b,unit)
        if hard<=min_gain:continue
        key=(int(rec['layer']),int(rec['axis']),round(float(rec['alpha']),7))
        s=shape.get(key)
        if s is None:continue
        soft=progress(rec['soft_action'],base_soft,unit)
        consistency=s['scale_consistency']
        # Hard progress dominates; continuous agreement guards decoding-only jumps.
        even_ratio=s['soft_even_norm']/max(1e-5,s['soft_odd_norm'])
        rank=(hard+.15*max(-.1,min(.1,soft))-.025*diff
              -.025*max(0.,-consistency)-.008*min(3.,even_ratio)-.008*float(rec['alpha']))
        candidate.append((rank,hard,rec,soft,consistency))
    candidate.sort(key=lambda x:(x[0],x[1]),reverse=True)
    chosen=candidate[0] if candidate else None
    return {'chosen':({**chosen[2],'hard_gain':chosen[1],'soft_gain':chosen[3],
                       'shape_score':chosen[0],'scale_consistency':chosen[4]} if chosen else None),
            'candidates_eligible':len(candidate),'chords':[v for _,v in sorted(shape.items())],
            'abstained':chosen is None}


def test():
    x=np.zeros(7);x[-1]=-1;u=np.array([1.,0.,0.])
    p=x.copy();p[0]=.25;m=x.copy();m[0]=-.25
    o,e=chord(x,p,m)
    assert abs(o[0]-.25)<1e-12 and np.linalg.norm(e)<1e-12
    a=x.copy();a[0]=1
    assert progress(a,x,u)>0
    logits=np.zeros((7,256));levels=np.tile(np.linspace(-1,1,256),(7,1))
    assert soft_from_logits(logits,levels).shape==(7,)
    scan=[]
    for alpha in [.2,.5]:
        for s in (-1,1):
            a=x.copy();a[0]=s*alpha
            scan.append(dict(layer=24,axis=0,alpha=alpha,sign=s,action=a.tolist(),soft_action=a.tolist()))
    res=select(scan,x,x,u)
    assert res['chosen']['sign']==1 and not res['abstained'] and len(res['chords'])==2
    assert select([],x,x,u)['abstained']
    print('V18_SHAPE_TEST_OK')
if __name__=='__main__':test()
