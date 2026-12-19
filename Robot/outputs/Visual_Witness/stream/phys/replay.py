"""Replay from scratch on the original MuJoCo installation. Compare controls, states and traces."""
from run import *
from combine import check,get,parts
def replay(want):
    check(Path('bank.lock'))
    m,assets=build();q=homepose(m);idx=setup(m);r=refs(m,q)
    for i in want:
        p=parts()[i%24];qdir=p/'private'
        assert assets==get(qdir/'meta.json')['assets']
        init,plan,dirs=start(m,q,SEED,i)
        with np.load(qdir/f'h{i}.npz')as ar:assert np.array_equal(init,ar['init'])
        s=init
        for (k,h),row in zip(plan,get(qdir/f'h{i}.json')):
            tr,u,s,_=simulate(m,idx,s,r[f'h{k}_{h}'],k)
            assert sh(tr.tobytes())==row['trace'] and sh(u.tobytes())==row['control']and sh(s.tobytes())==row['end']
        seq=get(qdir/f'actions{i}.json')
        for mask in reversed(range(8)):
            state,pos=move(m,s,q,mask)
            assert sh(state.tobytes())==seq[6*mask]['state']
            for a in reversed(range(6)):
                tr,u,end,_=simulate(m,idx,state,r[f'a{a}'],a//2)
                row=seq[6*mask+a]
                assert sh(tr.tobytes())==row['trace']and sh(u.tobytes())==row['control']and sh(end.tobytes())==row['end']
        print('Verified independent reverse-order replay',i)
if __name__=='__main__':replay([int(x)for x in sys.argv[1:]]or[0])
