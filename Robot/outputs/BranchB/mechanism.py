"""Post-hoc external score interventions. Never part of the P2 method ranking."""
from factorial import *
def channels(m,s):
    def adjusted(n):
        raw,_=read_scores(m,'p2',s,n)
        neutral,_=read_scores(m,'p2',s,n,True)
        return z(raw-0.5*neutral)
    return adjusted('D'),adjusted('I')
def analyze():
    data={}
    decisions=read(R/'decisions.json')
    for m in models:
        d,i=channels(m,'U');e,j=channels(m,'W')
        def y(x):return eval_choice(x)[0]
        a,b,c,k=y(d+i),y(e+i),y(d+j),y(e+j)
        assert eval_choice(e+j)[1].tolist()==decisions[m]['W11']
        assert eval_choice(d+i)[1].tolist()==decisions[m]['U11']
        direct=((b-a)+(k-c))/2;inverse=((c-a)+(k-b))/2
        assert np.allclose(direct+inverse,k-a)
        data[m]=dict(counts=[int(x.sum())for x in (a,b,c,k)],D=stat(direct),I=stat(inverse),total=stat(k-a),
            changed_source=((a>k)&(y(e)>k)).sum().item(),phase_scores={s:dict(D=x.round(6).tolist(),I=u.round(6).tolist())for s,x,u in [('U',d,i),('W',e,j)]})
        print(m,{n:v for n,v in data[m].items() if n!='phase_scores'})
    return data
if __name__=='__main__':
    data=analyze();out=R/'mechanism.json'
    if out.exists():
        from recheck import verify_tree
        verify_tree(data,read(out))
    else:out.write_text(json.dumps(data,ensure_ascii=False,indent=1))
