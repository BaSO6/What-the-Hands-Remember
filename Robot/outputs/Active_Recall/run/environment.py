from seal import stream,Path,sha
import numpy as np,json
from itertools import permutations,product
from collections import Counter
MEM=stream(Path('results/history.bin'))
NAMES=['retry','backup','guard','pair']
ALL=list(product((0,1),repeat=3))
def vec(n):return tuple((n>>i)&1 for i in range(3))
def num(x):return sum(int(v)<<i for i,v in enumerate(x))
def relative(values,order):return tuple(values[i]for i in order)
def roles(w,rule):
    a,b,c,d=[w[k//3][k%3]for k in rule]
    u,v=(c,d)if a==b else (d,c)
    if u==v:v=next(i for i in w[0]if i!=u)
    return u,v,3-u-v
def target(t,s):
    a,b,c=s
    return (0,0 if a else 1,0 if c else 1,2 if a==b else 0)[t]
def preferred(t,s):
    j=target(t,s)
    return 2*j+s[j]
def mixture(w,old,env):
    # Ground truth generator, called only by simulated development sampling and scorer.
    if env=='iid':return [1/8]*8
    if env=='mirror':return [.5]+[0.]*6+[.5]
    z=[0.]*8
    for k,p in enumerate([.50,.30,.20]):
        mask=sum(1<<i for i in w[0][:k]if old[i])
        z[mask]+=p
    if env=='drift':return [.95*p+.05/8 for p in z]
    assert env=='queue'
    return z
def calibration():
    # Only development post-state measurements. No change flags.
    obs=np.load('phys/sensors.npy',mmap_mode='r')
    rnd=np.random.default_rng(254079)
    counts=np.zeros((8,8),int)
    for i,(w,old)in enumerate(MEM[:64]):
        k=num(relative(old,w[0]))
        for mask in rnd.choice(8,12,p=mixture(w,old,'queue')):
            current=(obs[i,mask]>0).astype(int)
            counts[k,num(relative(current,w[0]))]+=1
    return counts
def conditions(w,old,abc,model,counts):
    # Each belief is a tuple of pairs (current sign pattern in role coordinates, weight).
    if model=='iid':return tuple((i,1)for i in range(8))
    if model=='mirror':
        x=num(relative(old,abc));return tuple(sorted(((x,1),(x^7,1))))
    if model=='naive':return ((num(relative(old,abc)),1),)
    seq=w[0];prior=counts[num(relative(old,seq))]
    if not sum(prior):return conditions(w,old,abc,'iid',counts)
    order=[seq.index(z)for z in abc]
    z=[(num(relative(vec(i),order)),int(n))for i,n in enumerate(prior)if n]
    return tuple(sorted(z))
def learn():
    counts=calibration()
    assert counts.shape==(8,8)
    print(counts)
    Path('tables/dev_counts.json').write_text(json.dumps(counts.tolist()))
if __name__=='__main__':learn()
