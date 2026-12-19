"""Offline rescore from frozen outputs. Requires numpy and Python 3.10+. No torch or model access."""
from held_results import ROOT,HELD,jsonl,read,diff,sha,np,FAM,csv,json,REPS,SEED
from pathlib import Path
import itertools
L=ROOT/'out/latch'
ARMS=['two','iso','gateB','gateT','both']
PANELS=['gg','qg','qq']
def tab(p):
    with p.open()as f:return list(csv.DictReader(f))
def lock(p,skip=0):
    for line in p.read_text().splitlines()[skip:]:
        h,f=line.split('  ',1)
        path=ROOT.parent/'run'/f[5:] if f.startswith('main/') else ROOT/f
        assert sha(path)==h, f
def verify():
    for name in ['protocol','pre_run','pre_score']:lock(L/(name+'.sha256'))
    mem=list(jsonl(L/'memories.jsonl'))
    assert len(mem)==400
    a=read(L/'closed.json')
    assert a['n']==72000 and a['memory_sha256']==sha(L/'memories.jsonl') and a['prediction_sha256']==sha(L/'reads.jsonl')
    y=np.full((400,2,2),-1,np.int8)
    prev=tab(ROOT/'panda/public800/calibration.csv')+tab(ROOT.parent/'panda/dev/calibration.csv')
    data=tab(ROOT/'panda/public400/calibration.csv')
    assert len({r['initial_sha256'] for r in data+prev})==1240
    for i,r in enumerate(data):
        assert i==int(r['scene'])==mem[i]['scene'] and r['initial_sha256']==mem[i]['physical_id']
        assert sha(ROOT/f'panda/public400/frames/{i:03d}.png')==r['frame_sha256']
    for r in tab(ROOT/'panda/endpoints400.csv'):
        i=int(r['scene']);a='LR'.index(r['action'])
        assert mem[i]['physical_id']==r['initial_sha256'] and np.all(y[i,a]==-1)
        y[i,a]=int(r['left_success']),int(r['right_success'])
    assert np.isin(y,[0,1]).all()
    return y,mem
def vocab(m,mem):
    p=L/(m+'factor')
    raw=list(jsonl(p/'factor.jsonl'));res={}
    for arm,tests in [('two',('b','t')),('iso',('iso_b','iso_t'))]:
        r={a['input']:a['pair'] for a in jsonl(p/(arm+'.jsonl'))}
        assert len(r)==128 and set(r)=={x for z in mem for x in z['sensors']}
        words={a['prompt']:a for a in raw if a['version']in tests}
        opts={(x['input'],x['version']):x['selected'] for x in raw}
        assert all(v==''.join(opts[k,t] for t in tests) for k,v in r.items())
        res[arm]=dict(words=len(r),correct_B=sum(k[4]==v[0] for k,v in r.items()),correct_T=sum(k.split('|')[1][0]==v[1] for k,v in r.items()),
             unique_prompts=len(words),valid_raw=sum(a['output'].strip() in 'A B'.split() for a in words.values()),
             prompt_tokens=sum(a['ntok'] for a in words.values()))
        for row in mem:
            sensor=row['sensors'];q=row['memory'];s=q[m+'_'+arm]
            assert s==''.join(r[k] for k in sensor) and len(s)==16
            assert q[m+'_both']==''.join(k[4]+k.split('|')[1][0] for k in sensor)
            if arm=='two':
                for what,j in [('B',0),('T',1)]:
                    a=q[m+'_gate'+what]
                    assert len(a)==16 and a[j::2]==q[m+'_both'][j::2] and a[1-j::2]==s[1-j::2]
    return res
def main():
    assert __debug__
    y,mem=verify()
    out=dict(scenes=400,action_by_target_success=y.sum(axis=0).tolist(),resamples=REPS,seed=SEED,
             encoder={m:vocab(m,mem) for m in 'gq'})
    act={(p,a):np.full((400,2,2,3),-1,np.int8) for p in PANELS for a in ARMS}
    lang={m:{r['question']:r for r in jsonl(HELD/(m+'sem')/'language.jsonl')if r['version']==v} for m,v in [('g',3),('q',0)]}
    count=0
    for r in jsonl(L/'reads.jsonl'):
        s=r['scene'];j=r['round']-1;p=r['panel'];a=r['arm'];row=mem[s]
        d='LR'.index(r['target']);f='BT'.index(r['family']);i=r['template']
        q=lang[p[1]][r['question']]
        assert q['template']==i and q['family']==r['family'] and q['round']==j+1 and q['select']==r['role']
        assert r['physical_id']==row['physical_id']
        for x,k in [(q['role'],'both'),(r['role'],a)]:
            u='AB'.index(row['memory'][p[0]+'_'+k][2*j+x//2])^(x%2)
            assert r['current'].index('AB'[u])==(d if k=='both' and x==q['role'] else 'LR'.index(r['action']))
        assert act[p,a][s,d,f,i]==-1
        act[p,a][s,d,f,i]='LR'.index(r['action']);count+=1
    assert count==72000
    for p in PANELS:
        succ={};rates={}
        for a in ARMS:
            b=act[p,a];assert b.min()>=0
            target=np.arange(2)[None,:,None,None];correct=b==target
            succ[a]=y[np.arange(400)[:,None,None,None],b,target]
            rates[a]={}
            for fam,sl in FAM.items():
                v=succ[a][:,:,sl]
                rates[a][fam]=dict(n=v.size,successes=int(v.sum()),success=float(v.mean()),accuracy=float(correct[:,:,sl].mean()))
        paired={a:{fam:diff(succ[a][:,:,sl],succ['two'][:,:,sl]) for fam,sl in FAM.items()} for a in ('gateT','gateB','iso','both')}
        out[p]=dict(rates=rates,paired_against_two=paired)
        print(p,[(k,round(v['all']['success']*100,3)) for k,v in rates.items()],paired['gateT']['all'])
    (ROOT/'latch_results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
