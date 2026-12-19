"""Retain the step-80 supports. Recompute original laws and Correct3. No active probes at encode time."""
from audit import *
from tile import Priors,route,correction,adjust
from tile_gate import sha
from pub import capture
from improve import raw_vision
from key_round import KeyRefinement,change
from value_round import ValueUpdate
from equal import compress
import fcntl,rate
p=Path('formal/value');src=Path('formal/late')
plan=json.loads(Path('formal/value_plan.json').read_text())
def one(pol,prior,tail,uid,dst):
    tic=time.monotonic();s=prior.s
    panel=src/'panel'/(uid+'.npz');scene=src/'inputs'/panel.name
    with np.load(panel)as data,np.load(scene)as img:
        assert str(data['source'])==sha(scene) and e0.array_hash(img['img'])==str(img['image_sha'])
        lm=pol.model.language_model
        raw,hs=capture(lm)
        try:root,kv=prefill(pol,img['img'],str(img['lang']))
        finally:
            for h in hs:h.remove()
        u,rot=raw_vision(kv,raw,lm)
        prior.current(lm,kv)
        seq=torch.tensor(data['seq'],device='cuda');cut,cmd=decode_grid(pol,seq)
        assert np.array_equal(cmd,data['commands'])
        size=int(data['full'])
        assert size==kv[0][0].shape[2]*64*4096*2 and list(data['labels'])[-1]=='Correct3'
        def score(x):return tail.scores(x,root,seq,cut)[0][[0,3]]
        base=score(kv)
        assert np.array_equal(base,data['casts'][0,[0,3]])
        methods=[];cost=[];scores=[]
        def add(m,x,c):
            assert c*16==size*int(m[-1]) and m not in methods
            z=score(x)
            methods.append(m);cost.append(c);scores.append(z)
            return z
        for m in plan['four']:
            if m=='RateQuant4':pkt,c=rate.packet(u,rot,s,4)
            else:pkt,c,_=compress(m,kv,u,rot,s,verify=True)
            add(m,pkt,c)
            del pkt
        stats=[]
        for b in (4,3):
            pk,c,w,inc=route(prior,u,rot,b,False,False)
            y=add('WF4',pk,c) if b==4 else score(pk)
            if b==3:assert np.array_equal(y,data['casts'][1+data['labels'].tolist().index('WF3'),[0,3]])
            k=KeyRefinement(prior,lm,u,rot,inc,pk)
            moved=change(pk,k.run(1.,1)[0])
            del k
            for key,item in [('Correct',pk),('Refined',moved)]:
                shift=correction(prior,item)
                ctrl=adjust(u,item,inc,shift,1. if b==3 else .5)
                if b==3 and key=='Correct':assert np.array_equal(score(ctrl),data['casts'][-1,[0,3]])
                else:add(key+str(b),ctrl,c)
                del ctrl
            rule=plan['choice'][str(b)]
            active=moved if rule['key'] else pk
            shift=correction(prior,active)
            eta=rule['eta']
            ctrl=adjust(u,active,inc,shift,eta)
            agent=ValueUpdate(prior,u,ctrl,inc,shift,eta)
            coded,j=agent.solve(rule['gamma'])
            stats.append(j)
            add('Value'+str(b),coded,c)
            del agent,ctrl,coded,pk,moved,item,active
    assert np.isfinite(scores).all()
    tmp=dst.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,source=sha(panel),uid=uid,methods=methods,cost=cost,values=scores,base=base,stats=stats,freeze=sha(p/'freeze.sha'))
    tmp.replace(dst);print(uid,round(time.monotonic()-tic,3),torch.cuda.max_memory_allocated(),flush=True)
def main(s):
    setup(s);pol=e0.Policy();prior=Priors(s);tail=Tail(pol.model.language_model)
    out=p/'eval';out.mkdir(exist_ok=True)
    for t,i in itertools.product(range(10),range(50)):
        uid=f'{s}_{t}_{i:02}';file=out/(uid+'.npz')
        if file.exists():continue
        with file.with_suffix('.lock').open('a')as lk:
            try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if not file.exists():one(pol,prior,tail,uid,file)
if __name__=='__main__':main(sys.argv[1])
