"""Finite, equal-tree pilot comparing variants before a fresh prospective cohort."""
from compare_dev import *
from field_dev import input_arrays,reg
from itertools import product
def row(p,t0,z0,t1,z1):
    return np.r_[result(t0,z0,p[:len(z0)])[:2],result(t1,z1,p[len(z0):])[:2]]
def experiment(arg):
    nt,leaf,w,a=arg
    h,y=raw('dev');t0,z0=raw('design');t1,z1=raw('tuning')
    t=tuple(np.concatenate((r,s)) for r,s in zip(t0,t1))
    q=reg(input_arrays(h),y,input_arrays(t),np.ones(len(y)),leaf=leaf,nt=nt,seed=62190823)
    c=compare(h,y,t,1,w,a,nt=200-nt,seed=62190824)
    res=[]
    for g in [q,combine(q,c,a,.50,True),combine(q,c,a,.25,True)]:
        for choices in [g.argmax(1),10+g[:,10:].argmax(1)]:
            res.append('/'.join(map(str,row(choices,t0,z0,t1,z1))))
    return [*arg,*res]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(8) as pool:
        for v in pool.imap(experiment,product([120,160],[2,4],['strict','witness','base'],[1,0])):
            print(*v,flush=True)
