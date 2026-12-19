from pathlib import Path
import numpy as np, io,struct,itertools,json,re,hashlib,sys
from PIL import Image
R=Path(__file__).resolve().parent
M=R/'memory'
SHA=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_text())
def rows(f):return [json.loads(x) for x in f.read_text().splitlines()]
def seal(files,path):
    data={str(f.relative_to(R)):SHA(f) for f in sorted(files)}
    if path.exists():assert read(path)==data
    else:
        with path.open('x')as f:json.dump(data,f,sort_keys=True,indent=1)
    print(path.name,SHA(path))
def check(path):
    for p,h in read(path).items():assert SHA(R/p)==h,p
def merge():
    raw=rows(R/'droid/index.jsonl')
    ex={a['id']:a['instructions'] for a in rows(R/'droid/extra.jsonl')}
    answers={}
    for r in raw:
        i=r['id'];seen=set();queries=[]
        for s in r['instructions']+ex.get(i,[]):
            if not s:continue
            k=' '.join(re.findall(r'\w+',s.lower()))
            if k and k not in seen:
                seen.add(k);queries.append(s)
        if len(queries)>=2:answers[i]=queries[:2]
    order=np.random.default_rng(2026121911).permutation(sorted(answers))
    groups=order[:len(order)//4*4].reshape(-1,4).tolist()
    return answers,dict(groups=groups,tail=order[len(groups)*4:].tolist(),missing=[i for i in range(100)if i not in answers])
def frame(i):
    d=R/'droid/episodes'/('%03d'%i)
    with np.load(d/'signals.npz')as z:
        end=4*(len(z['joint_position'])-1)//5
        t=np.rint(np.linspace(0,end,9)).astype(int)
        q=z['joint_position'][end].astype('<f4')
        g=z['gripper_position'][:end+1][t].reshape(9)
    a=np.stack([np.array(Image.open(d/('%06d.jpg'%j)).convert('RGB')) for j in t])
    x=np.stack([np.asarray(Image.fromarray(u).resize((32,18),Image.Resampling.BOX)) for u in a]).astype(float)/255.
    return t,q,g,a,x
def choose(F):
    X=np.stack([a[-1] for a in F]);D=np.diff(X,axis=1,prepend=X[:,:1])
    A=np.abs(X[:,None]-X[None,:]).mean((3,4,5))+2*np.abs(D[:,None]-D[None,:]).mean((3,4,5))
    sel=[]
    for i,(_,_,g,_,_) in enumerate(F):
        def value(s):
            z=A[i,np.arange(4)!=i][:,list(s)].mean(1).min()
            return z+.05*(8-s[0])/8+.05*np.ptp(g[list(s)])
        sel.append(max([(*s,8)for s in itertools.combinations(range(8),2)],key=value))
    return sel
def size(method):return 131072 if method=='rich' else 32768
def pack(item,ix,method):
    t,q,g,a,x=item
    ix=list(ix)
    width=192
    im=Image.fromarray(np.hstack(a[ix])).resize((width*len(ix),108),Image.Resampling.LANCZOS)
    for qual in range(90,0,-5):
        buf=io.BytesIO();im.save(buf,'JPEG',quality=qual,optimize=True)
        body=buf.getvalue()
        head=struct.pack('<BBI',len(ix),qual,len(body))+q.tobytes()+t[ix].astype('<i4').tobytes()
        p=head+body
        if len(p)<=size(method):return p.ljust(size(method),b'\0'),len(p)
    raise RuntimeError('overflow')
def load(g,method):
    b=(M/f'{method}_{g:03d}.bin').read_bytes();n=size(method)
    assert len(b)==4*n
    ts=[];qs=[];imgs=[]
    for i in range(4):
        row=b[i*n:(i+1)*n]
        c,qual,h=struct.unpack('<BBI',row[:6]);k=34+4*c
        qs.append(np.frombuffer(row[6:34],'<f4'));ts.append(np.frombuffer(row[34:k],'<i4'))
        imgs.append(Image.open(io.BytesIO(row[k:k+h])).convert('RGB'))
        assert not any(row[k+h:])
    return imgs,np.stack(qs),np.stack(ts)
def build(groups):
    M.mkdir(exist_ok=True)
    stats={}
    for g,row in enumerate(groups):
        F=[frame(i) for i in row]
        for name,ids in dict(rich=[range(9)]*4,tail=[(8,)]*4,U=[(0,4,8)]*4,L=[(6,7,8)]*4,W=choose(F)).items():
            z=[pack(x,ix,name)for x,ix in zip(F,ids)]
            data=b''.join(x[0]for x in z)
            f=M/f'{name}_{g:03d}.bin'
            if f.exists():assert f.read_bytes()==data
            else:f.write_bytes(data)
            im,qs,ts=load(g,name)
            assert np.array_equal(qs,np.stack([f[1]for f in F]))
            stats.setdefault(name,[]).append(dict(bytes=sum(x[1]for x in z),t=ts.tolist()))
    (M/'stats.json').write_text(json.dumps(stats,indent=1))
    seal([*M.glob('*.bin'),M/'stats.json',R/'memory.py',R/'groups.json',R/'PROTOCOL_ZH.md'],R/'payload.lock')
if __name__=='__main__':
    ans,meta=merge()
    (R/'groups.json').write_text(json.dumps(meta,indent=1))
    print('eligible',len(ans),'groups',len(meta['groups']))
    build(meta['groups'])
    check(R/'payload.lock')
    data=[[[*ans[i]]for i in ids] for ids in meta['groups']]
    (R/'questions.json').write_text(json.dumps(data,ensure_ascii=False,indent=1))
    seal([R/'questions.json',R/'payload.lock',R/'droid/index.jsonl',R/'droid/extra.jsonl'],R/'release.lock')
