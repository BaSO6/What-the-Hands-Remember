"""Additional diagnostics, after locked scoring. No policy tuning."""
from exscore import *
from reader import query_role
from bank import bank,scores
def supplementary(m):
    Z0=Z/m;db=bank(Z0/'field.jsonl')
    def decode(t):
        vals=[]
        for j in range(4):
            f=[]
            for k in range(6):
                q,pm=field(t,j,k)
                f.append(norm(scores(db[q]))[np.argsort(pm)])
            vals.append(np.mean(f,axis=0))
        def scr(r):
            a,b,c,d=[EXT.index(i)for i in r]
            return max(vals[0][a]+vals[1][b],vals[0][b]+vals[1][a])+vals[2][c]+vals[3][d]
        return int(np.argmax(list(map(scr,M))))
    guess=np.array([decode(t)for t in QS])
    out=dict(field_correct=int((guess==ix).sum()))
    for ctrl in ['prompt','ours']:
        a,p=book(m,np.eye(24)[guess],ctrl)
        out[ctrl]=dict(success=sql(e[h,mask,a[64:],goal]).mean(),reads=sql(nread(p[64:])).mean())
    # Locked strategy differences and equalized number of queries.
    d=dict(np.load(Z0/'decisions.npz'))
    def score(k):
        a=d[k+'_a'][64:]
        return sql(e[h,mask,a,goal]).mean(),sql(nread(d[k+'_p'][64:])).mean()
    y,k=score('fit_budget')
    for option in ['temp','raw','hard_fit']:
        u,v=score(option+'_budget')
        s,c=score(option+'_free')
        if k>=v:
            mix=(k-v)/(c-v)
            out[option+'_matched']=dict(average=k,fit_minus_pp=100*(y-(u+(s-u)*mix)),alpha=mix)
    return out
def compute(m):
    result={}
    for run in [Path('results'),Z]:
        for p in sorted((run/m).glob('*.jsonl')):
            rr=list(bank(p).values())
            result[run.name+'_'+p.stem]=dict(calls=len(rr),tokens=sum(x['ntok']for x in rr),seconds=round(sum(x['sec_per_item']for x in rr),3))
    return result
if __name__=='__main__':
    x={m:dict(rechecks=supplementary(m),inference=compute(m))for m in ['gemma','qwen']}
    print(x)
    p=Z/'supplement.json'
    from check_platform import compare
    if '--verify'in sys.argv:assert compare(json.loads(p.read_text()),x)<1e-10
    else:p.write_text(json.dumps(x,indent=1))
