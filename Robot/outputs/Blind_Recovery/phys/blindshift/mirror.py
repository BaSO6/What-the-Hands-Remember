"""Create an unobserved post-history displacement. Does not consume main arm outcomes."""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from tri import *
from combine import rows,sha
def centers(d):
    local=np.array([.015,-.0016,.058])*SCALE
    return np.stack([d.body('mug'+k).xpos+d.body('mug'+k).xmat.reshape(3,3)@local for k in XS])
def move(m,state,q):
    d=restore(m,state);mj.mj_forward(m,d)
    before=centers(d);mass=np.empty((m.nv,m.nv))
    for k,y in XS.items():
        d.joint('cup'+k).qpos[1]+=2*(y-before[int(k),1])
    mj.mj_forward(m,d)
    now=centers(d)
    assert np.allclose(now[:,1]+before[:,1],2*np.array(list(XS.values())),atol=1e-12,rtol=0)
    for _ in range(300):
        mj.mj_fullM(m,mass,d.qM)
        ddq=5400*(q-d.qpos[:7])-145*d.qvel[:7]
        d.ctrl[:7]=mass[:7,:7]@ddq+d.qfrc_bias[:7]
        d.ctrl[7:]=[.04,-.04]
        mj.mj_step(m,d)
    mj.mj_forward(m,d)
    after=centers(d)
    assert np.max(abs(d.qvel))<.01 and not d.warning.number.any()
    assert np.max(abs(after-now))<.00005
    return snap(m,d),np.stack([before,now,after])
def main(b):
    os.chdir(HERE)
    dest=Path(f'part{b}');dest.mkdir()
    priv=dest/'private';priv.mkdir(mode=0o700)
    m,_=build();q=homepose(m);ids=setup(m)
    data=rows(Path('../public.jsonl'))[:24]
    states=[];moves=[];result=[];t0=time.monotonic()
    for i in range(b,24,4):
        part=Path('../formal')/f'part{i%5}'
        manifest={x['file']:x['hash']for x in rows(part/'sealed.jsonl')}
        for name in ('private/checkpoints.npy','private/references.npz'):
            assert sha(part/name)==manifest[name]
        pre=np.load(part/'private/checkpoints.npy')[i//5]
        orig=sh(pre.tobytes());assert orig==data[i]['physical_id']
        s,p=move(m,pre,q)
        states.append(s);moves.append(p)
        post=sh(s.tobytes())
        traces={}
        with np.load(part/'private/references.npz')as ref:
            for a in range(6):
                k=a//2
                tr,u,end,_=simulate(m,ids,s,ref[f'a{a}'],k)
                ok=[r['success']for r in metrics(tr)]
                traces[str(a)]=tr
                result.append(dict(scene=i,physical_id=orig,action=a,slot=k,direction=a%2,success=ok[k],
                    success0=ok[0],success1=ok[1],success2=ok[2],shifted_id=post,trace=sh(tr.tobytes()),
                    controls=sh(u.tobytes()),final=sh(end.tobytes())))
        np.savez_compressed(priv/f'traces{i}.npz',**traces)
        print('completed',i,'seconds',round(time.monotonic()-t0,1))
    np.save(priv/'checkpoints.npy',states);np.save(priv/'centers.npy',moves)
    (priv/'outcomes.jsonl').write_text(''.join(json.dumps(x)+'\n'for x in result))
    (dest/'seal.json').write_text(json.dumps({str(f):sha(f)for f in sorted(priv.iterdir())},indent=1))
if __name__=='__main__':main(int(sys.argv[1]))
