"""Count assignment and language-pair diagnostics in the frozen BranchB data.

No new inference or labels. A same-source pair need not be a paraphrase.
An other-source pair is NOT a minimal semantic intervention. All derived
observations within one four-record group share the same written memory.
"""
from pathlib import Path
import argparse,hashlib,json,csv,itertools
import numpy as np
BASE=Path(__file__).resolve().parents[2]/'BranchB'
read=lambda p:json.loads((BASE/p).read_text())
rows=lambda p:list(map(json.loads,(BASE/p).read_text().splitlines()))

def check_inputs():
    for lock,names in [('semantic.lock',['questions.json','review1.json','review2.json']),
                         ('release.lock',['questions.json','droid/extra.jsonl','droid/index.jsonl']),
                         ('p0.lock',['logits/p0_qwen.jsonl','logits/p0_gemma.jsonl','p0.json']),
                         ('p2.lock',['decisions.json','p2.json'])]:
        table=read(lock)
        for name in names:assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==table[name],name
    groups=read('groups.json')['groups']
    ep=[i for z in groups for i in z]
    assert len(ep)==len(set(ep))==68
    q=read('questions.json')
    reviews=np.array(read('review1.json'),bool)&np.array(read('review2.json'),bool)
    src={i:set() for i in range(100)}
    for path in ('droid/index.jsonl','droid/extra.jsonl'):
        for r in rows(path):src[r['id']].update(r['instructions'])
    for g,grp in enumerate(groups):
        for k,e in enumerate(grp):
            assert len(set(q[g][k]))==2 and set(q[g][k])<=src[e],(g,k)
    E=np.load(BASE/'phys/endpoint.npy').astype(bool)
    assert np.array_equal(E,np.eye(100,dtype=bool))
    outcomes=read('decisions.json')
    unique=set()
    with (BASE/'by_question.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            g,k,w=map(lambda s:int(row[s]),('group','target_slot','wording'))
            key=(row['model'],row['method'],g,k,w)
            assert key not in unique;unique.add(key)
            act=outcomes[key[0]][key[1]][g][2*k+w]
            assert act==int(row['chosen_slot']) and row['text']==q[g][k][w]
            assert groups[g][k]==int(row['target_episode']) and groups[g][act]==int(row['chosen_episode'])
            assert reviews[g,k]==bool(int(row['both_text_reviewers']))
            assert int(row['return_pass'])==int(E[groups[g][act],groups[g][k]])
    assert len(unique)==5712
    return groups,reviews,outcomes

def p0(model):
    d={tuple(r['id']):r['scores'] for r in rows(f'logits/p0_{model}.jsonl')}
    assert len(d)==2176
    for kind in ['rich','tail','last','null']:
        q=np.array([[np.mean([np.roll(d[kind,'D',g,h,j],j) for j in range(4)],axis=0)
                     for h in range(8)] for g in range(17)])
        yield 'p0_'+kind,q.argmax(2)

def audit(c,mask):
    # c[group, actual slot, phrasing]. Return and source identification
    # agree exactly here, as checked against the full execution matrix.
    c=np.asarray(c).reshape(-1,4,2)
    assert c.shape[:2]==mask.shape and np.isin(c,range(4)).all()
    ok=c==np.arange(4)[None,:,None]
    changed=c[:,:,0]!=c[:,:,1]
    either=ok[:,:,0]!=ok[:,:,1]
    both=ok.all(2)
    n=lambda x:int(np.sum(mask&x))
    r=dict(groups=int(mask.any(1).sum()),records=n(True),hits=int(ok[mask].sum()),
           changed=n(changed),pass_flip=n(either),changed_both_wrong=n(changed&~either),
           stable_wrong=n(~changed&~both),both_pass=n(both))
    pairs=[]
    for g,row in enumerate(mask):
        for i,j in itertools.combinations(np.flatnonzero(row),2):
            switches=int((c[g,i,:,None]!=c[g,j,None,:]).sum())
            two=int(ok[g,i].sum()*ok[g,j].sum())
            assert 0<=two<=switches<=4
            pairs.append((int(g),int(i),int(j),switches,two,int(two==4)))
    r.update(paired_groups=len(set(x[0] for x in pairs)),record_pairs=len(pairs),cross_queries=4*len(pairs),
             any_switch=sum(x[3] for x in pairs),two_pass=sum(x[4] for x in pairs),
             all_four_pass=sum(x[5] for x in pairs))
    assert r['records']==r['both_pass']+r['changed']+r['stable_wrong']
    assert r['changed']==r['pass_flip']+r['changed_both_wrong']
    assert r['hits']==r['both_pass']*2+r['pass_flip']
    return r,pairs

def test():
    mask=np.ones((1,4),bool)
    perfect=np.repeat(np.arange(4),2)
    good,_=audit(perfect,mask)
    assert good['changed']==0 and good['two_pass']==24 and good['all_four_pass']==6
    constant,_=audit(perfect*0,mask)
    assert constant['changed']==0 and constant['two_pass']==0 and constant['all_four_pass']==0
    wrong,_=audit((perfect+1)%4,mask)
    assert wrong['any_switch']==24 and wrong['two_pass']==0 and wrong['all_four_pass']==0
    different,_=audit([1,2,2,3,3,0,0,1],mask)
    assert different['changed']==4 and different['pass_flip']==0

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def main(out):
    test()
    groups,reviewed,decisions=check_inputs()
    out.mkdir(exist_ok=True,parents=True)
    totals=[];detail=[]
    for model,opts in decisions.items():
        for name,answer in list(p0(model))+list(opts.items()):
            for scope,mask in [('assigned',np.ones_like(reviewed)),('review_overlap',reviewed)]:
                row,pairs=audit(answer,mask)
                if name=='p0_rich':
                    src=read('p1.json')[model]['all' if scope=='assigned' else 'strict']
                    for stat,k in [('flips','pass_flip'),('switch','changed'),('both','both_pass')]:
                        assert row[k]==round(src[stat]['avg']*row['records'])
                totals.append(dict(model=model,method=name,scope=scope,**row))
                for g,i,j,s,t,w in pairs:
                    detail.append(dict(model=model,method=name,scope=scope,group=g,left=groups[g][i],
                       right=groups[g][j],out_of_four_switched=s,out_of_four_both_hit=t,all_four_hit=w))
            if name in ['p0_rich','U-ensemble','W-ensemble','W11']:
                print(model,name,*[list(z[k] for k in ['hits','changed','pass_flip','both_pass','any_switch','two_pass','all_four_pass']) for z in totals[-2:]])
    write_csv(out/'by_method.csv',totals);write_csv(out/'by_pair.csv',detail)
    print(len(totals),len(detail))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    main(p.parse_args().out)
