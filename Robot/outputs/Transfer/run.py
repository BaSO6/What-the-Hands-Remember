from pathlib import Path
import sys,hashlib,json,time,numpy as np,torch
from coder import encode_all, unpack
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'Storage'))
import evaluate as ev
import total as earlier
from packet import capacity,raw
W=Path('work/g9')
S=D.parent/'Storage'
def digest(s):return hashlib.sha256(s).hexdigest()
def pack_evaluate(b,w,stage,trial,methods,encoder=encode_all,decoder=unpack):
    folder=D/stage
    path=folder/trial;path.mkdir(exist_ok=True,parents=True)
    existing=path/(w+'.npz')
    if existing.exists() and (path/(w+'.json')).exists():return
    fresh=(stage=='fresh')
    data=Path('work/g8/panel') if fresh else Path('work/g7/beam')
    des=(folder if fresh else S)/'design'/(w+'.json')
    b.bind(w,data)
    T=list(map(tuple,json.loads(des.read_text())['T']))
    P=b.prompt.cpu().view(64,b.n,128)
    save=W/stage/trial/w;save.mkdir(exist_ok=True,parents=True)
    result={'T':np.array(T)}
    records=[]
    with np.load(D.parent/'Geometry'/stage/'stress'/(w+'.npz')) as z:
        assert np.array_equal(z['T'],T)
        for key in ['raw','fisher']:
            for suffix in ['','_cond','_greedy']:result[key+suffix]=z[key+suffix]
    def test(name,v,record):
        f=save/(name+'.pt')
        a,g,c=ev.calculate(b,T,v.view(b.shape).to(b.dev),name=='raw',f)
        assert a.min()>0 and a.sum()<=1+1.e-10
        result[name]=a;result[name+'_cond']=c;result[name+'_greedy']=np.array(g)
        record.update(world=w,method=name,n=b.n,src=digest(raw(P)),restored=digest(raw(v)),logits=digest(f.read_bytes()))
        records.append(record)
    def check(name,buf,used,v,side):
        assert len(buf)==capacity(b.n) and used<=len(buf)
        f=save/(name+'.bin');f.write_bytes(buf)
        s=f.read_bytes();assert s==buf
        vec=v(s)
        assert vec.shape==P.shape and torch.isfinite(vec).all()
        test(name,vec,dict(total=len(buf),used=used,side=side,packet=digest(s)))
    for k,buf,used in encoder(P,methods):
        check(k,buf,used,decoder,len(buf)-capacity(b.n)+getattr(decoder,'side',102912))
    np.savez_compressed(existing,**result)
    (path/(w+'.json')).write_text(json.dumps(records,indent=1))
    print(stage,w,len(records),round(time.time()-start,1),flush=True)
def run(stage,trial,methods,encoder=encode_all,decoder=unpack):
    global start
    start=time.time()
    names=ev.worlds() if stage=='dev' else [w for w,r in json.loads((D/stage/'frames.json').read_text()).items() if 'tick' in r]
    b=ev.Block()
    for w in names:pack_evaluate(b,w,stage,trial,methods,encoder,decoder)
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],sys.argv[3:])
