"""Check the matched placement experiment and calculate scene-paired intervals offline."""
import json, itertools, csv, numpy as np
from held_results import ROOT,HELD,read,sha,jsonl,interval
from latch_results import tab,lock
from variants import move,trim
L=ROOT/'out/position'
def groups():
    for r,a,b,x in itertools.product('AB',repeat=4):
        y='AB'[int(x=='A')]
        for core in [a+'|'+x+y+'|'+x+b,a+x+'|'+y+x+'|'+b]:
            for extra in itertools.product('AB',repeat=3):
                yield [move('red='+r+' scan='+core,''.join(extra),k)for k in range(4)]
def validate(m,mem):
    words=list(groups())
    assert len(words)==256
    domain={w for v in words for w in v}
    assert len(domain)==832
    raw=list(jsonl(L/(m+'factor')/'factor.jsonl'))
    tbl={r['input']:r['pair']for r in jsonl(L/(m+'factor')/'two.jsonl')}
    assert set(tbl)==domain|{trim(x)for x in domain} and len(raw)==2*len(tbl)
    for r in raw:
        assert r['selected']==tbl[r['input']]['bt'.index(r['version'])]
        options=r['options'];pre=r['output'].strip()
        assert r['selected']==(pre if pre in ['A','B'] else options[np.argmax(r['lr_logits'])].strip())
    for z in mem:
        q=z['memory'][m]
        for j,w in enumerate(z['sensors']):
            assert w in words
            assert len({trim(x)for x in w})==1
            assert q['both'][j*2:j*2+2]==w[0][4]+w[0].split('|')[1][0]
            assert q['trim'][j*2:j*2+2]==tbl[trim(w[0])]
            for k in range(4):assert q['k'+str(k)][j*2:j*2+2]==tbl[w[k]]
    a=dict(groups=len(words),distinct_untrimmed=len(domain),unique_prompts=len(raw),
        valid_unconstrained=sum(r['output'].strip() in ['A','B'] for r in raw),
        tokens=sum(r['ntok']for r in raw),trim_pairs={w:tbl[w]for w in sorted(set(tbl)-domain)})
    for i,field in enumerate('BT'):
        good=lambda x:tbl[x][i]==[x[4],x.split('|')[1][0]][i]
        a[field]=dict(any_changed=sum(len({tbl[x][i]for x in w})>1 for w in words),
          correct_by_k=[sum(good(w[k])for w in words) for k in range(4)],
          trimmed_correct=sum(good(trim(w[0]))for w in words),
          length_sets=[sorted({r['ntok'] for r in raw if r['input']in domain and r['version']==field.lower()})])
    return a
def stat(x):
    v=x.reshape(256,-1).mean(axis=1)
    return dict(mean=float(v.mean()),ci95=interval(v))
def main():
    assert __debug__
    for k in ['protocol','pre_run','pre_score']:lock(L/(k+'.sha256'))
    c=read(L/'closed.json');arms=c['arms']
    assert arms==['k0','k1','k2','k3','trim','both','current']
    assert sha(L/'reads.jsonl')==c['prediction_sha256'] and sha(L/'memories.jsonl')==c['memory_sha256']
    mem=list(jsonl(L/'memories.jsonl'))
    data=tab(ROOT/'panda/public256/calibration.csv')
    assert len({x['physical_id']for x in mem})==len(data)==len(mem)==256
    for i,r in enumerate(data):
        assert mem[i]['physical_id']==r['initial_sha256'] and r['frame_sha256']==sha(ROOT/f'panda/public256/frames/{i:03d}.png')
    y=np.full((256,2,2),-1,np.int8)
    for r in tab(ROOT/'panda/endpoints256.csv'):
        s=int(r['scene']);a='LR'.index(r['action'])
        assert mem[s]['physical_id']==r['initial_sha256'] and np.all(y[s,a]==-1)
        y[s,a]=int(r['left_success']),int(r['right_success'])
    assert np.isin(y,[0,1]).all()
    lang={x['question']:x for x in jsonl(HELD/'gsem/language.jsonl') if x['version']==3}
    act={m:np.full((256,2,2,3,7),-1,np.int8)for m in 'gq'}
    for r in jsonl(L/'reads.jsonl'):
        s=r['scene'];row=mem[s];j=r['round']-1;t='LR'.index(r['target']);f='BT'.index(r['family']);i=r['template']
        q=lang[r['question']];role=q['role'];sel=r['role']
        assert r['physical_id']==row['physical_id'] and (q['round'],q['family'],q['template'],q['select'])==(j+1,r['family'],i,sel)
        for m in 'gq':
            assert np.all(act[m][s,t,f,i]==-1)
            def choose(a,x):
                bit=row['memory'][m][a][2*j+x//2]
                return 0 if bit=='?'else r['current'].index('AB'['AB'.index(bit)^(x%2)])
            assert choose('both',role)==t
            act[m][s,t,f,i]=[choose(a,sel)for a in arms]
            assert ''.join('LR'[x] for x in act[m][s,t,f,i])==r['actions'][m]
    out=dict(n=256,action_by_target=y.sum(axis=0).tolist())
    for m,x in act.items():
        assert x.min()==0
        target=np.arange(2)[None,:,None,None,None]
        success=y[np.arange(256)[:,None,None,None,None],x,target]
        sw=(x[...,:4]!=x[...,0:1]).any(axis=-1)
        wc=(success[...,:4]!=success[...,0:1]).any(axis=-1)
        rates={a:dict(success=float(success[...,k].mean()),B=float(success[:,:,0,:,k].mean()),
                T=float(success[:,:,1,:,k].mean()),correct=float((x==target)[...,k].mean()))for k,a in enumerate(arms)}
        z=success[...,4,None]-success[...,:4]
        out[m]=dict(vocab=validate(m,mem),rates=rates,
            change={f:dict(n=int(sw[:,:,i].size),action=int(sw[:,:,i].sum()),lift=int(wc[:,:,i].sum()),
            **stat(sw[:,:,i]))for i,f in enumerate('BT')},
            change_T_minus_B=stat(sw[:,:,1].astype(float)-sw[:,:,0]),
            trim_minus_mean=dict(**stat(z),rescued=int((z==1).sum()),harmed=int((z==-1).sum()),n=int(z.size)))
    (ROOT/'position_results.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,ensure_ascii=False))
if __name__=='__main__': main()
