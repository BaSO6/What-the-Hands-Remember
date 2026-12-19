"""Closed-loop branch rescore and scene/letter group bootstrap. Python >=3.10, NumPy."""
import numpy as np
import json,csv,hashlib,sys
from pathlib import Path
import design,rep_design
from format_m import prompt
BASE=Path(__file__).resolve().parents[1]
D=BASE if (BASE/'panda').exists() else BASE.parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def load(f):return json.loads(f.read_text())
def jl(f):return list(map(json.loads,f.read_text().splitlines()))
def write(path,rows):
    with path.open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def weights(n):
    rng=np.random.default_rng(20261219)
    return np.asarray([np.bincount(v,minlength=n)for v in rng.integers(n,size=(20000,n))],dtype=float)/n
def resolve(path):
    if path.startswith('mech/'):return BASE/path[5:]
    return D/path
def score(d,savepath=None):
    rep=d is rep_design;n=288 if rep else 320
    R=BASE/('rep' if rep else 'results');P=savepath or R
    for f,sk in [('design',1),('capture',0)]:
        for line in (R/(f+'.lock')).read_text().splitlines()[sk:]:
            h,p=line.split('  ',1);assert sha(resolve(p))==h,p
    closed=load(R/'locked_decisions.json');seal=load(R/'sealed.json')
    assert closed['choices']==sha(R/'decisions.jsonl') and closed['sealed']==sha(R/'sealed.json')
    assert seal['records']==sha(R/'records.jsonl') and seal['events']==sha(R/'events.jsonl')
    for p,h in seal['banks'].items():assert sha(resolve(p))==h,p
    ev=jl(R/'events.jsonl');mem=jl(R/'records.jsonl');qs=jl(R/'decisions.jsonl')
    arms=seal['arms'];K=len(arms);assert arms==list(d.METHODS)+['rule','current']
    assert len(qs)==12*n==closed['n'] and len(ev)==len(mem)==n
    assert len(set(x['id']for x in ev))==n
    y=np.full((n,2,2),-1,np.int8)
    for r in csv.DictReader((D/f'panda/endpoints{n}.csv').open()):
        s=int(r['scene']);act='LR'.index(r['action'])
        assert r['initial_sha256']==ev[s]['id'] and y[s,act,0]==-1
        y[s,act]=int(r['left_success']),int(r['right_success'])
    assert np.isin(y,[0,1]).all()
    out=dict(n=n,action_by_target=y.sum(axis=0).tolist(),arms=arms,primary=d.PRIMARY,panels={},writers={})
    lang={m:{x['question']:x for x in jl(D/f'out/held/{m}sem/language.jsonl')if x['version']==v}for m,v in [('g',3),('q',0)]}
    lang['new']={x['question']:x for x in jl(BASE/'results/test_gemma/lang.jsonl')}
    out['role_scores']={m:sum(x['role']==x['select']for x in bank.values())for m,bank in lang.items()}
    assert all(len(v)==96 for v in lang.values())
    solos=['slot','slot_pair','isolate','isolate_pair','card','card_pair'] if rep else []
    allarms=arms+['solo_'+a for a in solos];N=len(allarms)
    inds=range(K)
    acc={};scenes=[]
    stage=n//len(d.LABELS);W=weights(n);G=weights(len(d.LABELS))
    def contrast(x):
        v=x.reshape(n,-1).mean(1)
        return dict(delta=float(v.mean()),rescued=int(np.sum(x==1)),harmed=int(np.sum(x==-1)),
           ci=np.quantile(W@v,[.025,.975]).tolist(),ci_names=np.quantile(G@v.reshape(-1,stage).mean(1),[.025,.975]).tolist(),
           by_name=dict(zip(d.LABELS,v.reshape(-1,stage).mean(1).tolist())))
    for m in ['gemma','qwen']:
        t={};tally={}
        for solo in ([False,True] if rep else [False]):
            for label in d.LABELS:
                rows=jl(R/f'test_{m}'/(label+('_solo' if solo else '')+'.jsonl'))
                b={x['text']:x for x in rows};b['labels']=label
                assert len(b)==len(rows)+1
                t[solo,label]=b
                for sty in (['slot','isolate','card']if solo else d.STYLES):
                    for f in 'bt':
                        ts={prompt(w,f,label,sty)for w in d.words()}
                        key=('solo_'if solo else '')+sty+'_'+f
                        ctr=tally.setdefault(key,[0,0,0,0])
                        ctr[0]+=len(ts);ctr[1]+=sum(b[q]['output'].strip()in list(label)for q in ts)
                        ctr[2]+=sum(b[q]['ntok']for q in ts);ctr[3]+=sum(b[q]['sec_per_item']for q in ts)
        out['writers'][m]=tally
        addr=np.full((n,N,16),-1,np.int8);tie=np.zeros((n,N,16),bool)
        for s,(r,z)in enumerate(zip(ev,mem,strict=True)):
            assert r['scene']==z['scene']==s and r['letters']==d.LABELS[s//stage]
            for j,w in enumerate(r['sensed']):
                assert tuple(w) in set(d.words())
                for k,a in enumerate(allarms):
                    if a in ('rule','current'):
                        v=w[0]+w[2][0]if a=='rule'else '??'
                        addr[s,k,j*2:j*2+2]=['AB?'.index(x)for x in v]
                    else:
                        sty,op=d.METHODS[a.removeprefix('solo_')]
                        for i,f in enumerate('bt'):
                            value=d.get(sty,f,w,op,t[k>=K,r['letters']])
                            addr[s,k,j*2+i]='AB'.index(d.sign(value,d.tiecoin(s,j,i)))
                            tie[s,k,j*2+i]=value==0
                    if k<K:
                        assert ''.join('AB?'[bit]for bit in addr[s,k,j*2:j*2+2])==z['records'][m][a][j*2:j*2+2]
        for read in ['g','q','new']:
            tag=m[0]+read
            flags=np.zeros((n,12),int)
            actions=np.zeros((n,12,N),np.int8);good=np.zeros_like(actions)
            success=np.zeros_like(actions);neutral=np.zeros_like(actions,dtype=float)
            for r in qs:
                s=r['scene'];j=r['round'];f='BT'.index(r['family']);target='LR'.index(r['target'])
                l=r['template'];idx=f*6+target*3+l
                row=lang[read][r['new' if read=='new'else 'q']]
                v=r['sel'][read];truth=r['truth']
                assert (row['select'],row['role'],row['round'],row['family'],row['template'])==(v,truth,j+1,r['family'],l)
                layout='AB'.index(ev[s]['current'][0])
                assert addr[s,arms.index('rule'),2*j+truth//2]^(truth%2)^layout==target
                pos=2*j+v//2
                acts=addr[s,:,pos]^(v%2)^layout
                acts[arms.index('current')]=0
                assert ''.join('LR'[x]for x in acts[:K])==r['choices'][tag]
                flags[s,idx]+=1;actions[s,idx]=acts;good[s,idx]=acts==target
                success[s,idx]=y[s,acts,target]
                neutral[s,idx]=np.where(tie[s,:,pos],y[s,:,target].mean(),y[s,acts,target])
            assert np.all(flags==1)
            rates={a:dict(success=float(success[:,:,k].mean()),lifted=int(success[:,:,k].sum()),
                accuracy=float(good[:,:,k].mean()),tie_half=float(neutral[:,:,k].mean()),
                color=float(success[:,:6,k].mean()),order=float(success[:,6:,k].mean()),
                field_ties=int(tie[:,k].sum())) for k,a in enumerate(allarms)}
            contrasts={}
            plans=[(d.PRIMARY,a)for a in ['raw','slot','clean','isolate','card','rule','isolate_pair']if a!=d.PRIMARY]
            if read=='g':
                plans+=[(a,b)for a,b in [('slot_pair','slot'),('card_pair','card'),('isolate_pair','isolate'),('card_pair','slot'),('slot','raw'),('card','slot'),('card_pair','rule')]]
                if rep:plans.extend([('solo_card_pair','solo_slot'),('solo_card_pair','solo_card'),('solo_card_pair','card_pair')])
            for a,b in dict.fromkeys(plans):
                delta=success[:,:,allarms.index(a)]-success[:,:,allarms.index(b)]
                contrasts[a+'-'+b]=contrast(delta)
            out['panels'][tag]=dict(rates=rates,contrasts=contrasts)
            if read=='g':
                for s in range(n):
                    scenes.append(dict(model=m,scene=s,name=ev[s]['letters'],**{a:int(success[s,:,k].sum())for k,a in enumerate(allarms)}))
                print(n,m,[(a,round(100*rates[a]['success'],2)) for a in ['raw','slot','isolate','isolate_pair','card','card_pair','rule']])
                print(d.PRIMARY,contrasts[d.PRIMARY+'-slot'])
    write(P/'by_scene.csv',scenes)
    (P/'metrics.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    score(rep_design if sys.argv[1]=='rep' else design)
