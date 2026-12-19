"""Recompute acquisition sets offline, independently of any simulated labels. Audit sealed choices before local interpretation."""
from late_select import *
import collections
r=P/'zarchive/late'
prior=fit('fit2')
def audit(i):
    uid=probes[i];f=uid+'.npz';a=load(r/'panel'/f)
    observations=a['commands'];z=prior(observations)
    q=events(np.stack([a['base'],*a['p']]))[1]
    info=[]
    for pool in [11,9]:
        d=q[1:pool+1]-q[0]
        opt,K=options(observations,q[0],d,z,i)
        grouped=collections.defaultdict(list);different=set()
        for row in csv.DictReader(open(r/'selected'/(uid+'.csv'))):
            if row['pool']!=str(pool):continue
            assert row['uid']==uid and 0<=int(row['pick'])<pool
            if int(row['budget'])==0:
                assert not row['requested'] and '/'not in row['rule']
                grouped['none'].append(row['rule']);continue
            k,method=row['rule'].split('/')
            ix=list(map(int,row['requested'].split()))
            assert len(ix)==int(row['budget'])==8 and len(np.unique(observations[ix],axis=0))==8
            if set(ix)!=set(opt[k]):different.add(k)
            grouped[k].append(method)
        assert len(grouped.pop('none'))==8 and len(grouped)==20
        assert all(sorted(x)==['affine','idw','mix','moderate','rbf','weak']for x in grouped.values())
        info.append(dict(uid=uid,pool=pool,changed=' '.join(sorted(different)),active_rules=120,distinct_commands=8,recomputed_sets=20,zero_probe_rules=8))
    return info
if __name__=='__main__':
    import multiprocessing as mp
    assert len((r/'selected.sha').read_text().splitlines())==2000
    with mp.get_context('spawn').Pool(3)as pool:rows=sum(pool.map(audit,range(2000),chunksize=10),[])
    with Path('../../outputs/ACL_KV_20261215/formal/late/local_repeat.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(len(rows),sum(x['recomputed_sets']for x in rows),sum(x['active_rules']for x in rows))
