"""Post-hoc identifiability audit; extra branch outcomes never affect P0 scoring."""
from generate import *
def run(worker,workers):
    refdir=Path('confirm/private')
    out=Path('unknown_future');out.mkdir(exist_ok=True)
    m,_=build();q=homepose(m);indices=setup(m)
    refs={(k,j):recipe(m,q,XS[str(k)]+MAG*j) for k in range(3)for j in range(-2,3)}
    ids=list(range(4,120,5))
    for i in ids[worker::workers]:
        a=json.loads((refdir/f'{i:04}.json').read_text())
        s=np.load(refdir/f'{i:04}.npy')
        assert sh(s.tobytes())==a['checkpoint']
        bias=np.array(a['bias']);future=np.array(a['future'])
        alt=-bias if not future.any()else np.zeros(3,int)
        y=[]
        replay=[]
        for actual in (future,alt):
            v=[]
            for k in range(3):
                kv=[]
                for correction,tight in ACTIONS:
                    tr,end,_=run_sim(m,indices,s,refs[k,int(actual[k])+correction],k,weak=a['weak'],tight=tight)
                    kv.append(metrics(tr)[k]['success'])
                v.append(kv)
            y.append(v)
        assert y[0]==a['outcomes'],(i,y[0],a['outcomes'])
        (out/f'{i:04}.json').write_text(json.dumps(dict(scene=i,checkpoint=a['checkpoint'],original_future=future.tolist(),alternate_future=alt.tolist(),original=y[0],alternate=y[1])))
        print(i,'verified original and alternate',flush=True)
if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
