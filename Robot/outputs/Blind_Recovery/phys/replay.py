"""Exact re-execution with the matching physical engine and assets. Checks reverse-order invariance."""
from tri import *
from combine import rows
def verify_replay(split,scenes):
    os.chdir(Path(__file__).resolve().parent)
    m,hashes=build(); q=homepose(m);r=refs(m,q);idx=setup(m)
    workers=4 if split=='dev'else 5
    for i in scenes:
        p=Path(split)/f'part{i%workers}'/'private'
        meta=json.loads((p/'meta.json').read_text())
        assert meta['hashes']==hashes
        h=next(x for x in rows(p/'history.jsonl')if x['scene']==i)
        prior,plan,dirs=start(m,q,meta['seed'],i)
        assert np.array_equal(prior,np.load(p/'before_history.npy')[i//workers])
        s=prior
        for j,(k,z) in enumerate(plan):
            tr,u,s,pics=simulate(m,idx,s,r[f'h{k}_{z}'],k)
            t=h['stats'][j]
            assert (t['trace'],t['control'],t['end'])==tuple(sh(x.tobytes())for x in (tr,u,s))
        assert np.array_equal(s,np.load(p/'checkpoints.npy')[i//workers]) and sh(s.tobytes())==h['physical_id']
        records={x['result']['action']:x for x in rows(p/'results.jsonl')if x['result']['scene']==i}
        for a in reversed(range(6)):
            tr,u,end,pics=simulate(m,idx,s,r[f'a{a}'],a//2)
            t=records[a]
            assert (t['trace'],t['control'],t['end'])==tuple(sh(x.tobytes())for x in (tr,u,end))
        print('Exact',split,i,'three misses + six choices in reverse order')
if __name__=='__main__':
    assert sys.argv[1]in ('dev','formal')
    verify_replay(sys.argv[1],list(map(int,sys.argv[2:])))
