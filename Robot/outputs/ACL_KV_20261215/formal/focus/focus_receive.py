"""Reserve unstarted Spatial and Object WF3 batches and import completed work without replacing files."""
from stats import *
from plus_stats import read
import fcntl,time,os
src=P/'focus/transfer'
dest=P/'extra_closed'
held={}
for s,t,g in itertools.product(['spatial','object'],range(10),range(5)):
    name=f'{s}_{t}_{g}_WF3'
    f=open(dest/(name+'.lock'),'a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    held[name]=f
print('reserved',len(held),flush=True)
while held:
    for name in list(held):
        a=src/(name+'.json');h=src/(name+'.sha')
        if not (a.is_file() and h.is_file()):continue
        assert (src/'parity').is_file()
        assert h.read_text().strip()==sha(a)
        s,t,g,m=name.split('_')
        r=json.loads(a.read_text());out=dest/a.name
        assert r['method']==m=='WF3' and len(r['history'])==10
        for j,seq in enumerate(r['history']):
            i=int(g)*10+j;uid=f'{s}_{t}_{i:02}'
            sc=load(P/'scene'/(uid+'.npz'))
            assert r['init'][j]==[i,str(sc['initial']),str(sc['image_sha']),str(sc['body'])]
            assert np.allclose(r['states'][j],sc['state'],rtol=0.,atol=1.e-10)
            assert r['language']==str(sc['lang']) and seq[-1][3]==r['success'][j] and len(seq)==r['steps'][j]
            assert np.isfinite([x[1]for x in seq]).all()
        if out.exists():assert sha(out)==sha(a)
        else:os.link(a,out)
        assert len(read(s,int(t),int(g),m))==10
        held.pop(name).close();print('admitted',name,flush=True)
    if held:time.sleep(60)
(src/'done').touch()
