"""Scene-grouped recovery readers and decision-loss-aware history packet selection.

Training may inspect only dev/private outcomes. Confirmation paths read public
records and packets only, and never infer the target before selecting the archive.
"""
import argparse
import hashlib
import itertools
import json
import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

SEED = 62190823
PACKET_BYTES = 4096
MEMORY_BYTES = 32768
POSITIONS = [(0.,0.),(0.,-.04),(0.,-.02),(0.,.02),(0.,.04)]
ACTIONS = np.array([(x,y,g,t) for g,t in [(.024,.45),(.017,.45),(.013,.95)]
                    for x,y in POSITIONS])
ACTION_FEATURE = np.column_stack([
    np.ones(15), ACTIONS[:,0]/.025, ACTIONS[:,1]/.04,
    (.024-ACTIONS[:,2])/.011, (ACTIONS[:,3]-.45)/.5,
])
PAIRS = list(itertools.combinations(range(4), 2))
SINGLE = [(i,) for i in range(4)]
MASKS = [()] + SINGLE + PAIRS
UNIFORM = (0, 3)
RECENT = (2, 3)
NOMINAL = np.array([.46, 0.0, .053])


def finite(array):
    return np.nan_to_num(np.asarray(array, dtype=np.float64),
                         nan=0.0, posinf=0.0, neginf=0.0)


def safe_log(a):
    a = finite(a)
    return np.sign(a)*np.log1p(np.abs(a))


def observable_response(samples):
    """Independent of physical rendering internals; use only RGB track and proprioception."""
    track = samples[:,8:11]
    valid = (track[:,2] > 0) & (track[:,0] >= 0) & (track[:,1] >= 0)
    valid_ids = np.flatnonzero(valid)
    start = track[valid_ids[0],:2] if len(valid_ids) else np.zeros(2)
    lift = np.where(valid, (start[1]-track[:,1]), 0.)
    high = float(lift[4:].max())
    end_lift = np.mean(lift[-2:][valid[-2:]]) if np.any(valid[-2:]) else 0.
    slip = max(0., high-end_lift)
    contact = np.minimum(samples[:,4], samples[:,5])
    motor = np.abs(samples[:,6:8]).mean(axis=1)
    grip = samples[:,3]
    horizontal = np.where(valid, track[:,0]-start[0], 0.)
    return np.array([
        high, end_lift, slip, horizontal[-1],
        valid.mean(), np.mean(contact[3:]), np.min(contact[4:]),
        np.mean(contact[-3:]>.15), np.max(contact[3:]), np.min(grip[3:]),
        np.mean(grip[5:]), np.mean(motor[3:]), np.max(motor[3:]),
    ])


def response_estimate(actions, responses):
    """Estimate a local action->observable response map and invert it over fixed candidate skills.

    Every coefficient comes from the four archived probes themselves. Unobserved
    actuator directions are shrunk towards zero; no simulator modes or outcome
    labels are used for this inverse estimate.
    """
    design = ACTION_FEATURE[actions]
    inverse = np.linalg.solve(design.T@design + np.diag([.05,.8,.8,.8,.8]),
                              design.T@responses)
    predicted = ACTION_FEATURE@inverse
    residual = responses - design@inverse
    leverage = np.einsum('ni,ij,nj->n', ACTION_FEATURE,
                         np.linalg.inv(design.T@design+np.diag([.05,.8,.8,.8,.8])),
                         ACTION_FEATURE)
    return np.r_[predicted.ravel(), inverse.ravel(),
                 np.sqrt(np.mean(residual**2, axis=0)), leverage]


def event_features(samples, action, slot):
    scaled = samples.copy()
    scaled[:,:3] -= NOMINAL + np.array([0., (-.18,0.,.18)[slot],0.])
    scaled[:,4:8] = safe_log(scaled[:,4:8])
    response = observable_response(samples)
    return np.r_[ACTION_FEATURE[action,1:], scaled.ravel(), response]


def image_features(jpeg, slot):
    """Small deterministic raw JPEG descriptor, plus target-sensitive shape moments."""
    from io import BytesIO
    image = Image.open(BytesIO(jpeg)).convert('RGB')
    assert image.size == (480,96), image.size
    result = []
    for j in range(3):
        frame = image.crop((160*j,0,160*(j+1),96))
        arr = np.asarray(frame, dtype=float)
        ch = slot
        other = np.delete(arr,ch,axis=2).max(axis=2)
        mask = (arr[:,:,ch] > 45) & (arr[:,:,ch] > other*1.2+12)
        ys,xs = np.where(mask)
        if len(xs) > 4:
            x,y = xs/160.,ys/96.
            mx,my = x.mean(),y.mean()
            shape = [mx,my,len(xs)/(160*96),x.min(),x.max(),y.min(),y.max(),
                     np.std(x),np.std(y),np.mean((x-mx)*(y-my))]
        else:
            shape = [-1,-1,0.,0,0,0,0,0,0,0]
        # Full frame pooled values preserve coarse scene geometry and color context.
        pooled = np.asarray(frame.resize((4,3),Image.Resampling.BOX),dtype=float).ravel()/255.
        result.extend(shape)
        result.extend(pooled)
    return np.array(result)


def read_public(root, split):
    paths = sorted((root/split/'public').glob('[0-9][0-9][0-9][0-9]'))
    if not paths:
        raise ValueError('No public scenes in '+split)
    rows = []
    for path in paths:
        records = json.loads((path/'rec.json').read_text())
        assert len(records) == 3 and all(len(events) == 4 for events in records)
        for slot,events in enumerate(records):
            actions = np.array([e['action'] for e in events],dtype=np.int64)
            assert ((actions>=0)&(actions<len(ACTIONS))).all()
            # Actual archive representation is little-endian float16. The reader,
            # baselines and writer all use that precision for the compact table.
            samples = np.asarray([e['samples'] for e in events],dtype='<f2')
            assert samples.shape == (4,10,11) and np.isfinite(samples).all()
            samples_f = samples.astype(float)
            jpgs = [(path/f'{slot}_{e}.jpg').read_bytes() for e in range(4)]
            assert all(0<len(x)<=PACKET_BYTES for x in jpgs)
            desc = np.array([image_features(j,slot) for j in jpgs])
            resp = np.array([observable_response(x) for x in samples_f])
            tele = np.concatenate([np.eye(3)[slot]]+[event_features(s,a,slot)
                        for s,a in zip(samples_f,actions)])
            rows.append(dict(scene=int(path.name),slot=slot,path=path,actions=actions,
                             samples=samples,samples_f=samples_f,jpgs=jpgs,
                             visual=desc,tele=tele,resp=resp,
                             inverse=response_estimate(actions,resp)))
    return rows


def archive_digest(scene_rows, masks):
    """Serialize each object's whole compact table plus exactly two padded RGB packets."""
    payload = bytearray(b'RWCT\x01')
    for row, mask in zip(scene_rows,masks):
        assert len(mask)==2 and tuple(sorted(mask))==tuple(mask)
        payload.extend(bytes([row['slot'],*row['actions']]))
        payload.extend(row['samples'].astype('<f2',copy=False).tobytes())
        payload.extend(bytes(mask))
        for event in mask:
            packet = row['jpgs'][event]
            payload.extend(struct.pack('<H',len(packet)))
            payload.extend(packet)
            payload.extend(bytes(PACKET_BYTES-len(packet)))
    assert len(payload) <= MEMORY_BYTES
    # Hash the actual variable-length payload. Methods all serialize the same
    # number of fields/packets, and use the same 32 KiB maximum.
    digest = hashlib.sha256(payload).hexdigest()
    return dict(packets=[list(m) for m in masks],bytes=len(payload),sha256=digest)


def feature(rows, mask, inverse=False):
    out=[]
    for row in rows:
        visual = np.zeros_like(row['visual'])
        if mask:
            visual[list(mask)] = row['visual'][list(mask)]
        presence=np.isin(np.arange(4),mask).astype(float)
        f=np.r_[row['tele'],presence,visual.ravel()]
        out.append(np.r_[f,row['inverse']] if inverse else f)
    return np.array(out)


def writer_feature(rows):
    return np.array([np.r_[r['tele'],r['visual'].ravel(),r['inverse']] for r in rows])


def tele_feature(rows, inverse=False):
    return np.array([np.r_[r['tele'],r['inverse']] if inverse else r['tele'] for r in rows])


class ActionReader:
    """Identical supervised Q reader for all memory selectors in an ablation."""
    def __init__(self, trees=False, seed=SEED):
        self.scale = StandardScaler()
        self.ridge = Ridge(alpha=24.)
        self.forest = (ExtraTreesRegressor(n_estimators=112,min_samples_leaf=2,
                      max_features=.45,n_jobs=2,random_state=seed) if trees else None)

    def fit(self, x, y):
        z = self.scale.fit_transform(x)
        self.ridge.fit(z,y)
        if self.forest is not None:
            self.forest.fit(x,y)
        return self

    def q(self,x):
        prediction=np.clip(self.ridge.predict(self.scale.transform(x)),0.,1.)
        if self.forest is not None:
            prediction=.5*prediction+.5*self.forest.predict(x)
        return prediction


def pooled_conflict(y_i, y_j):
    """Pairwise loss if the two histories become indistinguishable; range 0 to 0.5."""
    return .5*(y_i.max()+y_j.max(axis=1)-(y_i[None,:]+y_j).max(axis=1))


def fit_writer(dev, y, features, groups):
    """Dev-only grouped cross-fitting for Witness and event removal attribution.

    W: in each mask, pair an unseen development scene with similar compact
    histories from the other folds and measure pooled decision regret.
    A: on a held-out dev scene, remove either retained event and compare
    decision regret using a shared trained ridge surrogate, as well as no packet.
    Event importance is computed only from out-of-fold predictions. The writer
    then fits a forest to estimate both kinds of risk from the whole observable
    pre-write history, without a query-specific target or confirmation labels.
    """
    n=len(dev)
    labels_w=np.zeros((n,len(PAIRS)))
    oof_regret={m:np.full(n,np.nan) for m in MASKS}
    splitter=GroupKFold(n_splits=min(5,len(np.unique(groups))))
    slots=np.array([r['slot'] for r in dev])
    for fold,(train,test) in enumerate(splitter.split(groups,groups=groups)):
        allx=np.concatenate([features[m][train] for m in MASKS])
        ally=np.tile(y[train],(len(MASKS),1))
        r=ActionReader(trees=False).fit(allx,ally)
        for mask in MASKS:
            choices=r.q(features[mask][test]).argmax(axis=1)
            oof_regret[mask][test]=y[test].max(axis=1)-y[test,choices]
        for mi,mask in enumerate(PAIRS):
            x=features[mask]
            sc=StandardScaler().fit(x[train])
            # Distances compare like slots; cap high-dimensional standardized
            # outliers to avoid dominant visual nuisance channels.
            z=np.clip(sc.transform(x),-5.,5.)
            for i in test:
                candidates=train[slots[train]==slots[i]]
                assert len(candidates)
                distances=np.mean((z[candidates]-z[i])**2,axis=1)
                nearest=candidates[np.argsort(distances,kind='stable')[:8]]
                labels_w[i,mi]=pooled_conflict(y[i],y[nearest]).mean()
    assert all(np.isfinite(v).all() for v in oof_regret.values())
    # Conditional marginal increase when each retained event is deleted.
    # Add gain versus no visual packet to discourage selecting two useless packets.
    labels_a=np.column_stack([
        (oof_regret[()] - oof_regret[m]) +
        .5*(oof_regret[(m[0],)] + oof_regret[(m[1],)] - 2.*oof_regret[m])
        for m in PAIRS
    ])
    wdata=writer_feature(dev)
    def model(labels):
        f=ExtraTreesRegressor(n_estimators=150,min_samples_leaf=4,max_features=.55,
                             n_jobs=2,random_state=SEED+10)
        f.fit(wdata,labels)
        return f
    return model(labels_w), model(labels_a), dict(
        witness_dev_mean=labels_w.mean(axis=0).tolist(),
        attribution_dev_mean=labels_a.mean(axis=0).tolist(),
        oof_pair_regret=[float(oof_regret[m].mean())for m in PAIRS],
        oof_no_packet_regret=float(oof_regret[()].mean()))


def best_attempt(row):
    # Prefer stable visible lift (not brief high peak), with bilateral grip
    # support as a secondary signal. All four attempts are in the same table.
    r=row['resp']
    value=4.*r[:,1] + r[:,0] - 2.*r[:,2] + .015*r[:,7] + .007*np.log1p(r[:,6])
    return int(np.asarray(row['actions'])[np.argmax(value)])


def ray_xy(pixel):
    """Calibrated pinhole intersection with an approximate cup-center plane."""
    u,v=pixel
    pos=np.array([.98,0.,.45])
    xaxis=np.array([0.,1.,0.]);yaxis=np.array([-.573576436,0.,.819152044])
    forward=-np.cross(xaxis,yaxis)
    vf=np.tan(np.deg2rad(43./2.))
    direction=forward+(u-.5)*2*vf*(320./192.)*xaxis + (.5-v)*2*vf*yaxis
    return (pos+((.047-pos[2])/direction[2])*direction)[:2]


def before_pixel(row):
    # Most recent pre-approach visible target, otherwise look backwards. Do
    # not treat the final lifted object as a table-level ray intersection.
    arr=row['samples_f']
    for sample in reversed(arr[:,0,:]):
        if sample[8]>=0 and sample[10]>0:
            return sample[8:10]
    return np.array([.29+.21*row['slot'], .55])


def geometric_baseline(dev,test):
    dxy=np.array([ray_xy(before_pixel(r)) for r in dev])
    slots=np.array([r['slot'] for r in dev])
    center=np.array([np.median(dxy[slots==k],axis=0) for k in range(3)])
    out=[]
    for r in test:
        delta=ray_xy(before_pixel(r))-center[r['slot']]
        a=int(np.argmin(np.sum((np.array(POSITIONS)-delta[None,:])**2,axis=1)))
        old=best_attempt(r)
        idx=int(np.where(r['actions']==old)[0][0])
        response=r['resp'][idx]
        # A visible lift followed by a fall warrants slow acceleration, while
        # insufficient contact or no hold warrants tighter closure.
        tight=(response[0]<.05 or response[1]<.045 or response[7]<.6)
        slow=(response[2]>.035 or (tight and response[4]<.7))
        level=2 if slow else (1 if tight else 0)
        out.append(a+5*level)
    return np.array(out)


def run(root,output):
    dev=read_public(root,'dev')
    groups=np.array([r['scene'] for r in dev])
    # The only private paths in the policy implementation are in the dev split.
    label_cache={}
    for scene in sorted(set(groups)):
        private=root/'dev'/'private'/f'{scene:04}.json'
        label_cache[scene]=np.asarray(json.loads(private.read_text())['outcomes'],float)
    y=np.array([label_cache[r['scene']][r['slot']]for r in dev])
    assert y.shape==(len(dev),15) and np.isin(y,(0,1)).all()
    assert len(np.unique(groups))>=5
    test=read_public(root,'confirm')
    print('loaded',len(dev)//3,'dev and',len(test)//3,'public confirm scenes',flush=True)
    train_mask={m:feature(dev,m)for m in MASKS}
    writer_w,writer_a,summary=fit_writer(dev,y,train_mask,groups)
    print('grouped training complete',summary,flush=True)
    full=tele_feature(dev)
    xt=tele_feature(test)
    preds={}
    archives={}
    preds['rule_continue']=np.zeros(len(test),int)
    preds['rule_fixed_train_best']=np.full(len(test),np.argmax(y.mean(axis=0)),int)
    preds['rule_best_attempt']=np.array([best_attempt(r) for r in test])
    preds['rule_geometry_history']=geometric_baseline(dev,test)
    # Nearest neighbours over all compact historical telemetry, a nonparametric
    # action-history transfer rule with the same teacher outcomes as the method.
    sc=StandardScaler().fit(full)
    z=np.clip(sc.transform(full),-6,6)
    t=np.clip(sc.transform(xt),-6,6)
    near=[]
    for i,row in enumerate(test):
        dist=np.mean((z-t[i])**2,axis=1)
        ids=np.argsort(dist,kind='stable')[:7]
        near.append(np.argmax(y[ids].mean(axis=0)))
    preds['knn_all_compact']=np.array(near)
    for use_i in (False,True):
        xtrain=tele_feature(dev,use_i)
        xconfirm=tele_feature(test,use_i)
        r=ActionReader(trees=False).fit(xtrain,y)
        f=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=.6,
                              n_jobs=3,random_state=SEED)
        f.fit(xtrain,y)
        label='all_compact' + ('_inverse' if use_i else '')
        preds['ridge_'+label]=r.q(xconfirm).argmax(axis=1)
        preds['extra_trees_'+label]=f.predict(xconfirm).argmax(axis=1)
    # Shared uniform/recent selector and matched decoder, exactly same memory
    # allowance and supervision as any W/I/A combination.
    write=writer_feature(test)
    wscore=writer_w.predict(write)
    ascore=writer_a.predict(write)
    for use_i in (False,True):
        trainpair={m:feature(dev,m,use_i) for m in PAIRS}
        testpair={m:feature(test,m,use_i) for m in PAIRS}
        reader=ActionReader(trees=True,seed=SEED).fit(
            np.concatenate([trainpair[m]for m in PAIRS]),np.tile(y,(len(PAIRS),1)))
        # Work out each fixed candidate reader's predictions once, then select
        # the stored subset without consulting any confirmation outcome.
        predmatrix=np.column_stack([reader.q(testpair[m]).argmax(axis=1)for m in PAIRS])
        if use_i: prefix='inverse'
        else: prefix='shared'
        for name,mask in [('uniform',UNIFORM),('recent',RECENT)]:
            tag=prefix+'_'+name
            idx=PAIRS.index(mask)
            preds[tag]=predmatrix[:,idx]
            archives[tag]=[mask for _ in test]
        for use_w,use_a in itertools.product((False,True),repeat=2):
            tag=f'W{int(use_w)}I{int(use_i)}A{int(use_a)}'
            if not use_w and not use_a:
                chosen=np.full(len(test),PAIRS.index(UNIFORM),dtype=int)
            else:
                # Both are in decision-loss units. Witness reduces pooled
                # regret; attribution increases finite deletion gain.
                score=(-wscore if use_w else np.zeros_like(wscore)) + (
                    ascore if use_a else np.zeros_like(ascore))
                chosen=score.argmax(axis=1)
            preds[tag]=predmatrix[np.arange(len(test)),chosen]
            archives[tag]=[PAIRS[j] for j in chosen]
        print('shared reader I',int(use_i),'done',flush=True)
    # All telemetry-only baselines could store the compact event table alone;
    # give them the same bytes and two dummy uniform packets, which they ignore.
    # Report a true fixed serialization digest for each stored subset.
    result=[]
    for i in range(0,len(test),3):
        scene=test[i]['scene']
        assert [r['scene'] for r in test[i:i+3]]==[scene]*3
        assert [r['slot'] for r in test[i:i+3]]==[0,1,2]
        acc={}
        for name in preds:
            masks=archives[name][i:i+3] if name in archives else [UNIFORM]*3
            acc[name]=archive_digest(test[i:i+3],masks)
        result.append(dict(scene=scene,
            predictions={k:[int(a) for a in v[i:i+3]]for k,v in preds.items()},
            archives=acc))
    assert all(0<=a<15 for rec in result for v in rec['predictions'].values()for a in v)
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_suffix(output.suffix+'.tmp')
    temp.write_text(json.dumps(dict(seed=SEED,memory_cap=MEMORY_BYTES,
              dev_scenes=len(np.unique(groups)),summary=summary,
              methods=list(preds),scenes=result),indent=2))
    os.replace(temp,output)
    print('committed',len(result),'scene archives to',output,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('predictions_cpu.json'))
    args=p.parse_args()
    run(args.root.resolve(),args.output.resolve())
