"""Late-bound target AND one forbidden correction. No future query at write time."""
from pathlib import Path
from itertools import permutations,combinations
import json
import numpy as np
from run import save,loss,best_book,freeze,read,PRICE,risk_fit,risk_code,mse_fit,nearest,greedy

P=Path(__file__).resolve().parent
# Four menus. Index 0 means no restriction, 1..3 forbids that action.
ALLOWED=np.ones((4,4),bool)
ALLOWED[[1,2,3],[1,2,3]]=False


def rule(c):
    # c shape (..., objects, actions). Return (..., objects, menus).
    return np.where(ALLOWED,c[...,None,:],np.inf).argmin(-1)


def value(c):
    return np.where(ALLOWED,c[...,None,:],np.inf).min(-1).mean((-1,-2))


def choose(c,book):
    # Compare the expected cost of the entire response pattern, averaging all 8 queries.
    pred=np.zeros((len(c),len(book)))
    for obj in range(2):
        for m in range(4):
            pred+=c[:,obj,book[:,obj,m]]
    return (pred/8).argmin(1)


def cell_book(dev,ids,k):
    return np.array([rule((dev[ids==i] if (ids==i).any() else dev).sum(0)) for i in range(k)])


def merge(dev,k):
    # Each initial cell shares the entire 8-query optimal response pattern.
    _,labels=np.unique(rule(dev).reshape(len(dev),-1),axis=0,return_inverse=True)
    sums=np.zeros((labels.max()+1,2,4))
    np.add.at(sums,labels,dev)
    while len(sums)>k:
        i,j=np.triu_indices(len(sums),1)
        d=value(sums)
        increase=value(sums[i]+sums[j])-d[i]-d[j]
        assert increase.min()>-1e-8
        win=increase.argmin()
        sums[i[win]]+=sums[j[win]]
        sums=np.delete(sums,j[win],0)
    return rule(sums)


def separate(dev):
    # With at most one ban, first and second best suffice per object.
    candidates=np.array([[a if m!=a or m==0 else b for m in range(4)]
                         for a,b in permutations(range(4),2) if a!=0]+[[0]*4])
    alph=[]
    for j in range(2):
        scores=dev[:,j,candidates].mean(-1)
        best=min(combinations(range(len(candidates)),2),
                 key=lambda idx:scores[:,idx].min(1).mean())
        alph.append(candidates[list(best)])
    return np.array([[a,b] for a in alph[0] for b in alph[1]])


def fitted(dev,dev_p,test,test_p):
    # All codebooks are learned from dev alone. The fixed-menu writer is allowed
    # a new decoder from the same dev assignments for each of the four menus.
    yield 'constant',0,rule(dev.mean(0))[None],np.zeros(len(test),int)
    for bits in (2,4):
        b0=best_book(dev,2**bits)
        ids=loss(dev,b0).argmin(1)
        b=cell_book(dev,ids,len(b0))
        # Preserve the stored top actions for full menu and unused codes.
        for m in range(4):
            b[:,:,m]=np.where(ALLOWED[m,b0],b0,b[:,:,m])
        yield 'full_menu_writer',bits,b,loss(test,b0).argmin(1)
        # Matched greedy rule, but fitted for the unrestricted set only. Give its
        # reader the learned fallback for each ban. It sees no other side channel.
        b0=greedy(dev,2**bits)
        ids=loss(dev,b0).argmin(1)
        b=cell_book(dev,ids,len(b0))
        for m in range(4):
            b[:,:,m]=np.where(ALLOWED[m,b0],b0,b[:,:,m])
        yield 'open_only_merge',bits,b,loss(test,b0).argmin(1)
        b=merge(dev,2**bits)
        yield 'menu_aware_merge',bits,b,choose(test,b)
    b=separate(dev)
    yield 'separate',2,b,choose(test,b)
    t,_=risk_fit(dev_p,dev)
    yield 'risk',2,cell_book(dev,risk_code(dev_p,t),4),risk_code(test_p,t)
    cent,_=mse_fit(dev_p,dev)
    b=cell_book(dev,nearest(dev_p.reshape(len(dev),-1),cent),4)
    yield 'reconstruction',2,b,nearest(test_p.reshape(len(test),-1),cent)


def main():
    results,decoders,contrasts,payload={},{},[],{}
    with np.load(P/'toy.npz',allow_pickle=False) as z:
        for seed in z['seeds']:
            k=str(seed)
            dev_p,test_p=z[k+'_dev'],z[k+'_test']
            e=z[k+'_est']+PRICE*z['steps']
            dev,test=dev_p@e,test_p@e
            pred={}
            for method,bits,book,ids in fitted(dev,dev_p,test,test_p):
                assert book.shape[1:]==(2,4) and len(book)<=2**bits
                assert ALLOWED[np.arange(4),book].all()
                buf=freeze(ids,bits)
                assert len(buf)*8==bits*len(test)
                payload[f'{k}_{method}_{bits}']=np.frombuffer(buf,np.uint8)
                decoders[f'{k}_{method}_{bits}']=book.tolist()
                # Decode each target/menu from precisely the same packed buffer.
                a=np.empty((len(test),2,4),int)
                for m in range(4):
                    for q in (0,1):
                        a[:,q,m]=read(buf,len(test),bits,book[:,:,m],q)
                np.testing.assert_array_equal(a,book[ids])
                pred[(method,bits)]=a
            pred[('full_filter',-1)]=rule(test)
            for key,a in pred.items():
                fail=z['truth'][z[k+'_states'][:,:,None],a]
                steps=z['steps'][a]
                results.setdefault(key,[]).append(np.stack([fail+PRICE*steps,1-fail,steps],-1))
    rows=[]
    for (method,bits),items in results.items():
        data=np.stack(items)
        for m,label in enumerate(['all_open','no_realign','no_tighten','no_reset','equal_mix']):
            c,success,steps=(data if m==4 else data[:,:,:,m]).reshape(-1,3).mean(0)
            rows.append(dict(method=method,bits=bits,menu=label,cost=c,success=success,steps=steps))
            if m==4:
                print(method,bits,round(c,6),round(success,5))
    for bits,baseline in [(2,'separate'),(2,'risk'),(2,'full_menu_writer'),(2,'reconstruction'),(4,'full_menu_writer'),
                          (2,'open_only_merge'),(4,'open_only_merge')]:
        d=(np.stack(results[('menu_aware_merge',bits)])-np.stack(results[(baseline,bits)]))[...,0].mean((2,3))
        rng=np.random.default_rng(8014)
        sam=[]
        for _ in range(100):
            ix=rng.integers(2000,size=(100,3,2000))
            sam.extend(d[np.arange(3)[None,:,None],ix].mean((1,2)))
        lo,hi=np.quantile(sam,[.025,.975])
        contrasts.append(dict(bits=bits,method='menu_aware_merge',reference=baseline,
                              cost_difference=d.mean(),low=lo,high=hi))
    save('restricted_results.csv',rows)
    save('restricted_contrasts.csv',contrasts)
    (P/'restricted_books.json').write_text(json.dumps(decoders,indent=2)+'\n')
    np.savez_compressed(P/'restricted_messages.npz',**payload)


if __name__=='__main__':
    main()
