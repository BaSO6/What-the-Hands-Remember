"""Matched interventions. Give the neural writer and readout no scene label or outcome."""
from pathlib import Path
from PIL import Image
import hashlib,random,time,itertools
from execute_h import save,hashfile,emit,lines
from stimuli import stable,dataset,tile,query,render,reveal
from sense_h import current
from strict_h import strict_events
from sense_h import _layout,_lamp,_X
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
    assert w==2 and len(scan)==10 and first and marked
    return 'red='+marked+' scan='+scan,marked+first

from variants import trim
ROOT=Path('out/position')
arms=['k0','k1','k2','k3','trim','both','current']
def sensor(z):
    with Image.open(z['frame']) as f:im=f.convert('RGB')
    cen=[tuple(round(float(z['cal'][k+'_'+v])) for v in 'uv') for k in 'LR']
    pic={k:tile(im,cen,z['start'],k,(118,90)) for k in ['--','rb','br','g-','-g','ww']}
    data=[];sha=hashlib.sha256()
    for j,h in enumerate(z['hist']):
        a=strict_events(z,j,h);assert len(a)==10
        side=lambda x:['g-','-g'][x^z['start']]
        rng=random.Random(stable(z['physical_id'],'eight',j))
        extra=[side(rng.randrange(2)) for _ in range(3)]
        lo=int('r'in a[0]);hi=lo+9
        words=[];lat=[]
        for k in range(4):
            ev=a[:lo]+extra[:k]+a[lo:hi]+extra[k:]+a[hi:]
            for tag in ev:sha.update(pic[tag].tobytes())
            word,pair=monitor(pic[tag]for tag in ev)
            assert len(word)==21
            words.append(word);lat.append(pair)
        assert len(set(lat))==1 and len(set(trim(x) for x in words))==1
        assert len(set(''.join(sorted(x))for x in words))==1
        data.append((words,lat[0]))
    return data,sha.hexdigest()
def encode(tbl,data):
    a={'k'+str(k):''.join(tbl[w[k]]for w,l in data) for k in range(4)}
    a['trim']=''.join(tbl[trim(w[0])]for w,l in data)
    a['both']=''.join(l for w,l in data)
    a['current']='?'*16
    assert all(len(x.encode('ascii'))==16 for x in a.values())
    return a
def run():
    assert not (ROOT/'memories.jsonl').exists() and not (ROOT/'reads.jsonl').exists()
    states=dataset('panda/public256',256,74131)
    tbl={m:{r['input']:r['pair']for r in lines(ROOT/(m+'factor')/'two.jsonl')} for m in 'gq'}
    mf=ROOT/'memories.jsonl';rf=ROOT/'reads.jsonl'
    for z in states:
        data,h=sensor(z)
        emit(mf,[dict(scene=z['scene'],physical_id=z['physical_id'],sha=h,sensors=[w for w,l in data],
                       memory={m:encode(tbl[m],data) for m in 'gq'})])
    seal=hashfile(mf)
    save(ROOT/'sealed.json',dict(memory_sha256=seal,time=time.time(),seed=74131,query_seed=31632,n=256))
    reveal(states,31632)
    Q={r['question']:r['select'] for r in lines(Path('out/held/gsem/language.jsonl'))if r['version']==3}
    assert len(Q)==96 and hashfile(mf)==seal
    num=0
    for z,row in zip(states,lines(mf),strict=True):
        assert row['physical_id']==z['physical_id']
        cur=current(render(z,'current'));j=z['round'];batch=[]
        for d,f,i in itertools.product('LR','BT',range(3)):
            question=query(z,f,d,i,'',True);r=Q[question]
            resp={}
            for m in 'gq':
                acts=''
                for a in arms:
                    bit=row['memory'][m][a][2*j+r//2]
                    acts+='L' if bit=='?' else 'LR'[cur.index('AB'['AB'.index(bit)^(r%2)])]
                resp[m]=acts
            batch.append(dict(scene=z['scene'],physical_id=z['physical_id'],current=cur,round=j+1,target=d,
                family=f,template=i,question=question,role=r,actions=resp))
        emit(rf,batch);num+=len(batch)
    assert num==3072
    save(ROOT/'closed.json',dict(memory_sha256=seal,prediction_sha256=hashfile(rf),n=num,arms=arms,time=time.time()))
    print('Sealed',num*len(arms)*2,'decisions.')
if __name__=='__main__':run()
