"""Single-write, late-object toy evaluation. Python 3.10+, NumPy. No training archives required."""
import csv, hashlib, json
from itertools import combinations,product
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
JOINT=np.array(list(product(range(4),repeat=2)),int)
PRICE=.05
ACTIONS=['continue','realign','tighten','reset']


def loss(c,book):
    # c[i,j,a] is predicted cost, given visible history i, for object j and action a.
    return (c[:,0,book[:,0]]+c[:,1,book[:,1]])/2


def best_book(dev,k):
    # Exhaust over shared codebooks of k pairs of actions. No query in the writer.
    scores=loss(dev,JOINT)
    if k==16:
        return JOINT
    choices=np.array(list(combinations(range(16),k)),int)
    costs=[]
    for part in np.array_split(choices,(len(choices)+99)//100):
        costs.extend(scores[:,part].min(axis=2).mean(axis=0))
    return JOINT[choices[np.argmin(costs)]]


def greedy(dev,k):
    # One history per message initially grouped by the pair of decisions it would take.
    # Merge the two cells that increase total predicted cost least, then freeze decoder.
    label=loss(dev,JOINT).argmin(1)
    cells=[dev[label==v].sum(0) for v in np.unique(label)]
    while len(cells)>k:
        base=[a.min(1).sum() for a in cells]
        _,i,j=min((((cells[i]+cells[j]).min(1).sum()-base[i]-base[j])/2,i,j)
                  for i,j in combinations(range(len(cells)),2))
        cells[i]+=cells.pop(j)
    return np.array([a.argmin(1) for a in cells])


def decode_cells(dev,ids):
    return np.array([(dev[ids==v] if np.any(ids==v) else dev).mean(0).argmin(1)
                     for v in range(4)])


def risk_code(p,t):
    # One bit per object. Common cutoff optimized over a fixed dev-only grid.
    return ((1-p[:,:,0])>=t).astype(int)@np.array([2,1])


def risk_fit(p,dev):
    candidates=[]
    for threshold in np.arange(1,100)/100:
        ids=risk_code(p,threshold)
        d=decode_cells(dev,ids)
        score=loss(dev,d)[np.arange(len(dev)),ids].mean()
        candidates.append((score,threshold,d))
    _,threshold,d=min(candidates,key=lambda z:z[0])
    return threshold,d


def nearest(x,centers):
    return ((x[:,None,:]-centers[None,:,:])**2).sum(2).argmin(1)


def mse_fit(dev_p,dev):
    # Quantize both five-state posteriors using reconstruction, then learn the same decoder.
    x=dev_p.reshape(len(dev),-1).astype(float)
    rng=np.random.default_rng(8014)
    records=[]
    for _ in range(12):
        centers=x[rng.choice(len(x),4,replace=False)]
        for _ in range(60):
            codes=nearest(x,centers)
            new=np.array([x[codes==j].mean(0) if (codes==j).any() else centers[j] for j in range(4)])
            if np.array_equal(new,centers):
                break
            centers=new
        codes=nearest(x,centers)
        records.append((((x-centers[codes])**2).sum(),centers,decode_cells(dev,codes)))
    return min(records,key=lambda z:z[0])[1:]


def freeze(ids,bits):
    assert (ids>=0).all() and (ids<2**bits).all()
    if not bits:
        return b''
    shifts=np.arange(bits)
    return np.packbits((ids[:,None]>>shifts)&1,bitorder='little').tobytes()


def read(message,n,bits,book,q):
    # Only packed messages and the new query. n, bits and book are fixed metadata.
    if not bits:
        return np.full(n,book[0,q],dtype=int)
    raw=np.unpackbits(np.frombuffer(message,dtype=np.uint8),bitorder='little',count=n*bits)
    ids=raw.reshape(n,bits)@(1<<np.arange(bits))
    return book[ids,q]


def save(name,rows):
    with (P/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    details,summary,books,archive=[],[],{},{}
    with np.load(P/'toy.npz',allow_pickle=False) as z:
        for seed in z['seeds']:
            k=str(seed)
            dev_p,test_p=z[k+'_dev'],z[k+'_test']
            assert test_p.shape==(2000,2,5) and dev_p.shape==(800,2,5)
            n=len(test_p)
            estimated=z[k+'_est']+PRICE*z['steps']
            dev=dev_p@estimated
            test=test_p@estimated
            fitted={}
            for bits in [0,1,2,4]:
                book=best_book(dev,2**bits)
                fitted['decision_'+str(bits)]=(bits,book,loss(test,book).argmin(1))
            b=greedy(dev,4)
            fitted['merge_2']=(2,b,loss(test,b).argmin(1))
            threshold,b=risk_fit(dev_p,dev)
            fitted['risk_2']=(2,b,risk_code(test_p,threshold))
            centers,b=mse_fit(dev_p,dev)
            fitted['reconstruct_2']=(2,b,nearest(test_p.reshape(n,-1),centers))
            # Strong factorized baseline. Choose two allowed replies per object on dev.
            alphabets=np.array(list(combinations(range(4),2)))
            alph=[min(alphabets,key=lambda a:dev[:,j,a].min(1).mean()) for j in range(2)]
            b=np.array(list(product(*alph)))
            fitted['separate_2']=(2,b,loss(test,b).argmin(1))
            # Assignment only. No true terminal states or later target anywhere above.
            decoded={}
            for name,(nb,d,ids) in fitted.items():
                message=freeze(ids,nb)
                assert len(message)*8==nb*n
                assert np.array_equal(d[ids],np.column_stack([read(message,n,nb,d,q) for q in [0,1]]))
                # Query order cannot affect outputs. Restore object order after reading in reverse.
                decoded[name]=np.column_stack([read(message,n,nb,d,q) for q in [1,0]])[:,::-1]
                archive[k+'_'+name]=np.frombuffer(message,np.uint8)
                books[k+'_'+name]=dict(bits=nb,codebook=d.tolist(),message_bytes=len(message),
                                       sha256=hashlib.sha256(message).hexdigest())
            books[k+'_risk_2']['threshold']=float(threshold)
            early=test.argmin(2) # If q known before writing, encode its 4-way decision in two bits.
            np.testing.assert_array_equal(early,decoded['decision_4'])
            # Only now may the scorer see which object was queried and which state it was in.
            s=z[k+'_states']
            orig=z[k+'_query']
            truth=z['truth']
            steps=z['steps']
            for name,a in decoded.items():
                bitcount=fitted[name][0]
                failure=truth[s,a]
                cost=failure+PRICE*steps[a]
                orig_loss=cost[np.arange(n),orig]
                item=dict(method=name,bits=bitcount,cost=cost.mean(),success=(1-failure).mean(),
                          extra_steps=steps[a].mean(),original_query_cost=orig_loss.mean(),
                          same_choice_as_full=(a==early).mean(),different_response_AB=(a[:,0]!=a[:,1]).mean())
                details.append(dict(seed=k,**item))
                summary.append((item,cost.mean(1)))
    np.savez_compressed(P/'messages.npz',**archive)
    (P/'codebooks.json').write_text(json.dumps(dict(actions=ACTIONS,books=books),indent=2)+'\n')
    methods=list(fitted)
    per_history={m:np.stack([cost for item,cost in summary if item['method']==m]) for m in methods}
    for m in methods:
        rows=[v for v,c in summary if v['method']==m]
        item={a:float(np.mean([r[a] for r in rows])) for a in rows[0] if a not in ['method','bits']}
        details.append(dict(seed='all',method=m,bits=rows[0]['bits'],**item))
    save('metrics.csv',details)
    comparisons=[]
    for m,ref in [('decision_2','decision_4'),('decision_2','risk_2'),('decision_2','reconstruct_2'),
                  ('decision_2','separate_2'),('merge_2','decision_2')]:
        delta=per_history[m]-per_history[ref]
        rng=np.random.default_rng(8014)
        sims=[]
        for _ in range(100):
            indices=rng.integers(2000,size=(100,3,2000))
            sims.extend(delta[np.arange(3)[None,:,None],indices].mean((1,2)))
        lo,hi=np.quantile(sims,[.025,.975])
        comparisons.append(dict(method=m,reference=ref,cost_difference=delta.mean(),low=lo,high=hi))
    save('contrasts.csv',comparisons)
    for r in details:
        if r['seed']=='all':
            print(r['method'],'cost %.6f success %.6f agree %.5f'%(r['cost'],r['success'],r['same_choice_as_full']))
    print('Two bits given the target in advance yield exactly the four-bit late choices.')


if __name__=='__main__':
    main()
