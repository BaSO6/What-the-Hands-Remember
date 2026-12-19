"""New scenes. Fixed 7-flash design. No imports of physical scorer or private tables."""
from pathlib import Path
from PIL import Image
import collections,hashlib,random,json,time,sys,itertools
from execute_h import save,hashfile,emit,lines
from stimuli import stable,dataset,tile,query,render,reveal
from sense_h import _layout,_lamp,_X,current
from strict_h import strict_events
ROOT=Path('out/latch')
def frames(z):
    with Image.open(z['frame']) as f: im=f.convert('RGB')
    centers=[tuple(round(float(z['cal'][k+'_'+v])) for v in 'uv') for k in 'LR']
    pics={k:tile(im,centers,z['start'],k,(118,90)) for k in ['--','rb','br','g-','-g','ww']}
    for j,h in enumerate(z['hist']):
        seq=strict_events(z,j,h)
        side=random.Random(stable(z['physical_id'],'seventh',j)).randrange(2)^z['start']
        seq.insert(int('r'in seq[0]),['g-','-g'][side])
        assert len(seq)==12
        yield [pics[k] for k in seq]
def monitor(stream):
    """Latch the first post-white green via pixels. Keep full scan only for matched baselines and audit."""
    marked=first=None;w=0;scan=''
    for im in stream:
        lab=_layout(im)
        lights=''.join(_lamp(im,u) for u in _X)
        if lights in ('rb','br'):
            assert marked is None
            marked=lab[lights.index('r')]
        elif lights=='ww':
            w+=1; scan+='|'
        elif lights in ('g-','-g'):
            name=lab[lights.index('g')]
            if w==1 and first is None:first=name
            scan+=name
        else: assert lights=='--'
    assert w==2 and len(scan)==9 and first and marked
    return 'red='+marked+' scan='+scan,marked+first
def tables():
    t={}
    for mod in 'gq':
        for v in ['two','iso']:
            a=lines(ROOT/(mod+'factor')/(v+'.jsonl'))
            t[mod,v]={x['input']:x['pair'] for x in a}
            assert len(a)==len(t[mod,v])==128
    return t
def writers(p,t):
    results={}
    for m in 'gq':
        for a in ('two','iso','gateT','gateB','both'):
            y=''
            for inp,lat in p:
                b=t[m,'two'][inp]
                y+=dict(two=b,iso=t[m,'iso'][inp],gateT=b[0]+lat[1],gateB=lat[0]+b[1],both=lat)[a]
            assert len(y.encode('ascii'))==16 and set(y)<=set('AB')
            results[m+'_'+a]=y
    return results
def main():
    mem=ROOT/'memories.jsonl';pred=ROOT/'reads.jsonl'
    assert not mem.exists() and not pred.exists()
    states=dataset('panda/public400',400,59132)
    t=tables()
    for z in states:
        p=[];sha=hashlib.sha256()
        for j,row in enumerate(frames(z)):
            for im in row:sha.update(im.tobytes())
            if z['scene']==0 and j==0:
                for k,im in enumerate(row):im.save(ROOT/('tile_%02d.png'%k))
            p.append(monitor(row))
        emit(mem,[dict(scene=z['scene'],physical_id=z['physical_id'],sha=sha.hexdigest(),
            sensors=[x[0] for x in p],memory=writers(p,t))])
    seal=hashfile(mem)
    save(ROOT/'sealed.json',dict(memory_sha256=seal,time=time.time(),seed=59132,query_seed=84139,n=400))
    reveal(states,84139)
    Q={}
    for m,v in [('g',3),('q',0)]:
        Q[m]={r['question']:r['select']for r in lines(Path('out/held')/(m+'sem')/'language.jsonl')if r['version']==v}
        assert len(Q[m])==96
    assert hashfile(mem)==seal
    total=0
    for z,store in zip(states,lines(mem),strict=True):
        assert z['physical_id']==store['physical_id']
        cur=current(render(z,'current'))
        j=z['round']; batch=[]
        for d,f,i in itertools.product('LR','BT',range(3)):
            question=query(z,f,d,i,'',True)
            for panel in ('gg','qg','qq'):
                role=Q[panel[1]][question]
                for arm in ('two','iso','gateT','gateB','both'):
                    item=store['memory'][panel[0]+'_'+arm][2*j+role//2]
                    pick='AB'['AB'.index(item)^(role%2)]
                    action='LR'[cur.index(pick)]
                    batch.append(dict(scene=z['scene'],physical_id=z['physical_id'],panel=panel,arm=arm,
                        current=cur,round=j+1,target=d,family=f,template=i,question=question,role=role,action=action))
        emit(pred,batch);total+=len(batch)
    assert total==400*12*15
    save(ROOT/'closed.json',dict(memory_sha256=seal,prediction_sha256=hashfile(pred),n=total,time=time.time()))
    print('Sealed',total,'decisions.')
if __name__=='__main__': main()
