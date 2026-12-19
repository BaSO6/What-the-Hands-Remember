"""Tidy per-command exports and numerical coordinates for further analysis."""
import sys,csv,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
GEOM=HERE.parent/'ActionGeometry'
sys.path.insert(0,str(GEOM))
from action_grid import Grid,NAMES
def load(p):
    with (HERE/p).open() as f:return list(csv.DictReader(f))
def save(out,rows):
    with out.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    grid=Grid(json.loads((HERE/'evidence/E1_environment.json').read_text()))
    p=load('high/scores.csv')
    q=load('high/replacements.csv')
    h={(int(x['id']),int(x['ms'])):int(x['mug']) for x in load('high/physics.csv')}
    res=[]
    r=np.load(HERE/'g2/rotation/bf16.npz')
    def dist(l):
        v=np.exp(l-l.max(axis=1,keepdims=True))
        return v/v.sum(axis=1,keepdims=True)
    ratio=dist(r['edited'])/dist(r['baseline'])
    for i,x in enumerate(p):
        T=tuple(int(x[k]) for k in NAMES)
        assert int(x['id'])==int(q[i]['id'])==i
        _,cmd=grid.decode(T)
        w=float(x['p'])
        gate=[j for j,t in enumerate(r['prefixes']) if tuple(t)==T[:5]]
        actual=w*ratio[gate[0],T[5]] if gate else w
        res.append(dict(id=i,**{k+'_token':t for k,t in zip(NAMES,T)},
            **dict(zip(NAMES,cmd)),p_native=w,p_product=float(q[i]['product']),p_KV=actual,
            delta_KV=actual-w,in_gate=int(bool(gate)),greedy=int(i==12),
            **{f'mug_{ms}ms':h[i,ms] for ms in range(50,251,50)}))
    ref=load('g2/rotation/selected.csv')[0]
    for ms in range(50,251,50):
        assert abs(sum(z['delta_KV']*z[f'mug_{ms}ms'] for z in res)-float(ref[f'known{ms}']))<1e-14
    save(out/'commands.csv',res)
    d=np.load(HERE/'g2/shared/bf16.npz')
    np.savez_compressed(out/'operators.npz',J=d['J'],p=d['p'],C=d['C'],H=d['H'],
        CJ=np.einsum('ij,jk->ik',d['C'],d['J']),JtH=np.einsum('ij,ki->jk',d['J'],d['H']),
        T=d['T'],u=d['direction'],dp=np.einsum('ij,kj->ik',d['J'],d['direction']))
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'analysis')
