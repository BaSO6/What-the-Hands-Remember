"""Literal two-stage pooling specified in the protocol. Keep the one-stage audit separately."""
from factorial import *
def view(s):
    concat=[]
    for g in range(N):
        for im in load(g,s)[0]:
            concat.append([np.asarray(im.crop((192*k,0,192*(k+1),108)).resize((32,18),Image.Resampling.BOX).resize((8,6),Image.Resampling.BOX)).reshape(-1) for k in range(3)])
    b=np.array(concat)
    return dict(two_stage=mcr(b),binding_shift=mcr(b.reshape(N,4,3,144)[:,[3,0,1,2]].reshape(-1,3,144)),single_stage=geom(s)['delta'])
if __name__=='__main__':
    d={s:view(s) for s in ['U','L','W']}
    for v in d.values():assert abs(v['two_stage']-v['binding_shift'])<1e-10
    p=R/'phase_codes.json'
    if p.exists():
        doc=read(p)
        for k in d:
            for j in d[k]:assert abs(d[k][j]-doc[k][j])<1e-10
    else:p.write_text(json.dumps(d,indent=1))
    print('PASS geometry',d)
