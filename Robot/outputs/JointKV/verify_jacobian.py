"""Independent QR/SVD check of Jacobian factors and projected gains.
Optionally recompute both Gram matrices from all stored raw derivatives.
"""
import argparse,csv
from pathlib import Path
import torch
import numpy as np

ROOT=Path(__file__).resolve().parent
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def tensor(v):return torch.as_tensor(v,dtype=torch.double)
def gram(raw,K,V):
    assert tuple(K.shape)==tuple(V.shape)==(raw.shape[0],)*2
    half=raw.shape[1]//2
    peak=0.
    for s,G in ((0,K),(half,V)):
        M=torch.zeros_like(G)
        for i in range(s,s+half,8192):
            B=tensor(raw[:,i:min(i+8192,s+half)])
            M+=B@B.T
        peak=max(peak,((M-G).abs().max()/G.abs().max()).item())
        torch.testing.assert_close(M,G,rtol=5e-10,atol=5e-10)
    return peak

def run(raw):
    assert __debug__
    torch.set_num_threads(4)
    D=ROOT/'g2/shared'
    for prec in ('bf16','fp32'):
        f=np.load(D/(prec+'.npz'))
        K,V,F,J,p,B,H,C,alpha,X=(tensor(f[k]) for k in ('K','V','F','J','p','B','H','C','alpha','direction'))
        assert J.shape==(288,316) and int(np.prod(f['shape']))==2408448
        if raw:
            data=np.load(raw/'shared'/(prec+'.npy'),mmap_mode='c')
            print(prec,'scaled max Gram error',gram(data,K,V))
        torch.testing.assert_close(K+V,F@F.T,atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(J,p[:,None]*(B@F),atol=1e-13,rtol=1e-11)
        torch.testing.assert_close(alpha@F,X,atol=1e-9,rtol=1e-9)
        # Pick one independent row per non-reference level plus total.
        T=f['T']
        C1=tensor(np.vstack([np.ones(len(T))]+[(x==a) for x in T.T for a in np.unique(x)[1:]]))
        A=C1@J
        A/=A.norm(dim=1,keepdim=True)
        Q,R=torch.linalg.qr(A.T)
        assert A.shape[0]==19 and R.diag().abs().min() > 1e-10
        g=H@J
        projected=g-(g@Q)@Q.T
        result=projected.norm(dim=1)
        records=rows(D/(prec+'_summary.csv'))
        expected=tensor([float(x['unit_gain']) for x in records if x['scope']=='absolute'])
        torch.testing.assert_close(result,expected,atol=1e-11,rtol=1e-8)
        assert (C@J@X.T).abs().max()<1e-12
        print(prec,'288x316; rank',len(A),'max gain error',float((result-expected).abs().max()),
              'max CJu',float((C@J@X.T).abs().max()))
        for ms in (50,200):
            fd=[x for x in rows(D/(prec+'_steps.csv')) if int(x['ms'])==ms]
            for t in sorted(set(abs(float(x['step'])) for x in fd)):
                y={float(x['step']):float(x['actual']) for x in fd}
                slope=(y[t]-y[-t])/(2*t)
                print('central derivative',ms,t,slope,'relative error',slope/float(expected[ms//50-1])-1)
    D=ROOT/'g2/grip'
    for x in rows(D/'summary.csv'):
        name=x['world']+'_'+x['precision']
        f=np.load(D/(name+'.npz'))
        K,V,J,dh,u=(tensor(f[k]) for k in ('K','V','Jplus','delta_h','direction'))
        if raw:
            data=torch.load(raw/'grip'/(name+'.pt'),map_location='cpu',weights_only=True)
            gram(data['dlogodds'],K,V)
        a=J.sum(0)
        g=dh@J
        d=g-(a@g)/(a@a)*a
        assert abs(float(d.norm())/float(x['unit_gain'])-1)<1e-8
        assert abs(float(a@u))<1e-12*float(a.norm())
    print('PASS | 2 shared Jacobians, 10 gains, 8 gates', 'including all raw gradients' if raw else 'compressed only')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path)
    run(ap.parse_args().raw)
