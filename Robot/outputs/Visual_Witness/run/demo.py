"""Self-contained side-by-side rendering of the conditional update witness."""
from update_witness import *
from perception import decode_rgb
import base64
def demo():
    bank=dict(np.load('results/vision.npz'))
    hist=stream(R/'results/memory.bin')
    E=np.load(R/'phys/endpoints.npy')
    i=next(j for j,(w,o) in enumerate(hist) if j>0 and not any(o)and not hist[j-1][1][0])
    E0={}
    def image(j,k,v,d):
        tag='%03d/%d_%d_%d.jpg'%(j,k,v,d if v>=3 else 0)
        if tag not in E0:
            data=(R/'rgb'/tag).read_bytes()
            val=decode_rgb(data,v,bank)[0]
            assert tuple(int(z)for z in a[j,k,v,max(d-1,0)]if z!=9)==val
            E0[tag]='data:image/jpeg;base64,'+base64.b64encode(data).decode()
        return tag
    first=image(i-1,1,0,1)
    cases=[]
    path,L,_=front(abc,task)
    for k,d in product(range(8),(1,2)):
        choices=[]
        for x in (-1,1):
            pp=updated(x,1);p=path[(L@pp).argmin()]
            def look(v):
                return tuple(int(u) for u in a[i,k,v,d-1] if u!=9)
            dest,tr,w=execute(p,abc,task,look)
            assert dest==action(k,abc,task)
            shots=[]
            for v,y in tr:shots.append([int(v),list(y),image(i,k,v,d)])
            choices.append(dict(shots=shots,cost=float((L@pp).min()),side=int(dest%2),slot=int(dest//2),ok=int(E[i,k,dest,dest//2])))
        assert choices[0]['shots'][0][0]==3 and choices[1]['shots'][0][0]==4
        cases.append(choices)
    return dict(i=i,first=first,images=E0,cases=cases)
if __name__=='__main__':
    d=demo()
    text=Path('run/demo.template').read_text().replace('___EXAMPLE___',json.dumps(d,separators=(',',':')))
    f=Path('witness.html')
    if '--verify' in sys.argv:assert f.read_text()==text
    else:f.write_text(text)
    print('verified scene',d['i'],'16 cases, 32 RGB paths',len(d['images']))
