from confirm_eval import *
def recalc(m):
    E=physics();d=json.loads((root/'actions.json').read_text())[m]['new']
    ix,v,y,rr=read('new',d,E)
    mem=loadmem();M,T=info24()
    w=np.array(W).reshape(216,9);target=v['full_oracle']//2
    def hybrid(src,b,c):
        p=np.array(M)[rr[src]if src!='oracle'else ix]
        X=w[mem[b][0]];Y=w[mem[c][0]]
        cond=X[:,p[:,0]]==X[:,p[:,1]]
        cup=np.where(cond,Y[:,p[:,2]],Y[:,p[:,3]]).T
        act=cup*2+((mem[c][1][None,:]>>cup)&1)
        return E[np.arange(384)[None,:],act,target]
    out={}
    for src in ['verify','oracle','parse']:
        for prev in ['rank','response']:
            new='relation'
            a,b,c,d0=[hybrid(src,x,z)for x,z in [(prev,prev),(new,prev),(prev,new),(new,new)]]
            assert np.array_equal(a,y[prev+'_'+src]) and np.array_equal(d0,y[new+'_'+src])
            out[src+'_'+prev]=dict(counts=[int(t.sum())for t in (a,b,c,d0)],predicate_pp=round(float((b-a+d0-c).mean()*50),3),selector_pp=round(float((c-a+d0-b).mean()*50),3))
    return out
if __name__=='__main__':
    res={m:recalc(m)for m in ('gemma','qwen')}
    p=root/'attribution.json'
    if '--verify'in sys.argv:assert res==json.loads(p.read_text())
    else:p.write_text(json.dumps(res,indent=2))
    print(res)
