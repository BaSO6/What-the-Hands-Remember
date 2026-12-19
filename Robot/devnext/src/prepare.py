from pathlib import Path
import sys, numpy as np, hashlib,json,itertools, csv,time
def rows(p,x):
    with Path(p).open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=x[0].keys());c.writeheader();c.writerows(x)
def prep(src):
    start=time.perf_counter();a=dict(np.load('input/inputs.npz'));x=np.empty((320,224*224*3),np.float32)
    hashes=[json.loads(line) for line in Path('input/input_hashes.jsonl').read_text().splitlines()]
    for i in range(len(x)):
        b=(src/f'{i:03}.rgb').read_bytes()
        assert hashlib.sha256(str(((224,224,3),'|u1')).encode()+b).hexdigest()==hashes[i]['image_sha']
        x[i]=np.frombuffer(b,np.uint8)
    x/=255
    # Compute a label-free kernel. Only training rows are used to fit each fold.
    z=np.zeros((320,320),np.float64)
    for startcol in range(0,x.shape[1],4096):
        part=x[:,startcol:startcol+4096].astype('float64')
        z+=np.dot(part,part.T)
    z/=x.shape[1];z=(z+z.T)*.5
    assert np.isfinite(z).all()
    for i,j in [(0,1),(7,31),(31,319)]:assert abs(z[i,j]-np.mean(x[i].astype(float)*x[j]))<1e-12
    np.save('input/RGB_gram.npy',z)
    def pair(v):
        v=v.astype(float);v=(v-v.mean(0))/np.maximum(1.e-7,v.std(0))
        return np.mean((v[:,None]-v[None])**2,-1)
    G=z[7::8,7::8];d=np.diag(G);im=np.maximum(d[None,:]+d[:,None]-2*G,0)
    arrays=[im,pair(a['proprio'][:,-1]),pair(a['action'][:,-1]),pair(a['clock'][:,None])]
    # Normalize each distance by its mean over the 60 task-matched pairs.
    ij=[(i,j) for i in range(40) for j in range(i+1,40) if a['task'][i]==a['task'][j]]
    D=sum(v/np.mean([v[i,j] for i,j in ij]) for v in arrays)/4
    chosen=[]
    for t in range(10):
        h=list(np.where(a['task']==t)[0]);p=[]
        for j in h[1:]:
            left=[i for i in h[1:] if i!=j];p.append([(h[0],j),tuple(left)])
        chosen.extend(min(p,key=lambda k:sum(D[i,j] for i,j in k)))
    out=[]
    for i,j in ij:
        same=[bool(np.array_equal(v[i],v[j])) for v in (a['clock'],a['proprio'][:,-1],a['action'][:,-1])]
        same_im=hashes[8*i+7]['image_sha']==hashes[8*j+7]['image_sha']
        u=a['world'][i][-6:];v=a['world'][j][-6:]
        out.append(dict(task=a['task'][i],left=u,right=v,chosen=int((i,j) in chosen),distance=D[i,j],rgb_rmse=np.sqrt(im[i,j]),tick_gap=abs(a['clock'][i]-a['clock'][j]),proprio_scaled_mse=arrays[1][i,j],cmd_scaled_mse=arrays[2][i,j],image_equal=int(same_im),clock_equal=int(same[0]),prop_equal=int(same[1]),action_equal=int(same[2]),exact=int(all(same) and same_im)))
    rows('input/observable_pairs.csv',out)
    meta=dict(unique_images=len(set(r['image_sha'] for r in hashes[7::8])),unique_prop=len(np.unique(a['proprio'][:,-1],axis=0)),allpairs=len(ij),matches=len(chosen),exact=sum(r['exact'] for r in out),pairs_sha256=hashlib.sha256(Path('input/observable_pairs.csv').read_bytes()).hexdigest(),time_s=time.perf_counter()-start)
    Path('input/prepare.json').write_text(json.dumps(meta,indent=2));print(meta)
if __name__=='__main__':prep(Path(sys.argv[1]))
