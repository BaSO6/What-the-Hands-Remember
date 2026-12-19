"""Mechanism, AB counterfactual replay, and original/replication consistency diagnostics."""
import json,csv,sys,itertools
from pathlib import Path
from correct import correct,bank
from design import LABELS
import rep_design
B=Path(__file__).resolve().parents[1];R=B/'results'
def read(p):return json.loads(p.read_text())
def rows(p):return list(map(json.loads,p.read_text().splitlines()))
def run():
    d=B/'prior'/'out/position'
    ep={(int(x['scene']),x['action']):[int(x['left_success']),int(x['right_success'])]for x in csv.DictReader((B/'prior/panda/endpoints256.csv').open())}
    hist=rows(d/'memories.jsonl')
    ret={}
    for m in ('gemma','qwen'):
        scorer=bank(m,'AB');store=[]
        for e in hist:
            w=e['sensors'];slots=[correct('AB',v[0][4],v[0][11:],scorer)['stored']for v in w]
            store.append(''.join(slots))
        cnt={k:0 for k in ['success','rule_match','events','rescued','harmed']}
        for q in rows(d/'reads.jsonl'):
            i=q['scene'];j=q['round']-1;v=q['role'];t='LR'.index(q['target'])
            bit=store[i][2*j+v//2];act='LR'[q['current'].index('AB'['AB'.index(bit)^(v%2)])]
            y=ep[i,act][t];old=ep[i,q['actions'][m[0]][4]][t]
            cnt['events']+=1;cnt['success']+=y;cnt['rule_match']+=act==q['actions'][m[0]][5]
            cnt['rescued']+=int(y>old);cnt['harmed']+=int(y<old)
        single=read(R/('single_'+m+'.json'))
        t=single['tests'];base=single['ref']
        out=dict(replay=cnt,solo_bos=sum(x['bos']==base[str(x['recipient'])]for x in t),
             solo_all=sum(x['all']==base[str(x['donor'])]for x in t),n_tests=len(t),
             solo_ref=base,solo_transfer=[x for x in t if {x['recipient'],x['donor']}=={1,5}])
        for name,labels in [('results',LABELS),('rep',rep_design.LABELS)]:
            p=B/name;rec=rows(p/'records.jsonl');ev=rows(p/'events.jsonl')
            sc={n:bank(m,n)for n in labels}
            total=0;bad=0
            for z,rc in zip(ev,rec,strict=True):
                names=z['letters'];conv=str.maketrans('AB',names)
                b=''.join(correct(names,r.translate(conv),'|'.join([l,w,h]).translate(conv),sc[names],z['scene'],j)['stored']
                    for j,(r,l,w,h) in enumerate(z['sensed']))
                a=rc['records'][m];assert a['card_pair']==b
                total+=8;bad+=sum(x!=y for x,y in zip(b,a['rule']))
            q=read(p/'metrics.json')['panels'][m[0]+'g']
            # Among questions, count selection errors separately from failed physical executions.
            a=q['rates']['card_pair'];N=len(ev)*12;right=round(N*a['accuracy'])
            out[name]=dict(rounds=total,mismatched_bits=bad,queries=N,wrong_side=N-right,
                        correct_side_but_failed=right-a['lifted'],success=a['lifted'])
        ret[m]=out
    routes=read(R/'routes.json')
    for form,v in routes.items():
        for t in v['tests']:
            a,b,c,d=t['margins'];assert t['placebo_ok'] and t['joint_ok']
            t['interaction']=d-c-b+a;t['via_initial']=((b-a)+(d-c))/2;t['via_ple']=((c-a)+(d-b))/2
    ret['qwen_factorial']=routes
    (R/'follow.json').write_text(json.dumps(ret,indent=2)+'\n')
    for m in ('gemma','qwen'):print(m,ret[m]['replay'],ret[m]['rep'])
if __name__=='__main__':run()
