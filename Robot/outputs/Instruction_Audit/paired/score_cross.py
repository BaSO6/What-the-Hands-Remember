"""Outcome-based audit of crossed history × intent × wording, no ML needed.

Input rows are one JSON object per full group per policy. Score dispatch only
after predictions are locked. This checks logical consistency, not provenance.
A null choice counts as a failure. Unknown physical outcomes stop scoring.
Never use a repeated request as a new scene. No significance tests here.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,itertools,json,re
from math import isfinite

INTENTS=('whole','last')
def need(ok,msg):
    if not ok:raise ValueError(msg)
def valid_hash(v):return isinstance(v,str) and re.fullmatch('[a-f0-9]{64}',v)
def four(items):return [v for k in INTENTS for v in items[k]]
def rates(z):
    return {k:(round(z[k]/z[n],8) if z[n] else None) for k,n in [
        ('hits','n'),('L_para','paraphrases'),('flip','paraphrases'),('stable_wrong','paraphrases'),
        ('both_correct','paraphrases'),('S_pair','eligible'),('joint4','eligible_histories'),
        ('cross_history','cross_eligible'),('joint8','eligible_groups'),('common_success','common'),
        ('value_loss_if_merged','n')]}
def audit(row):
    q=row['qids'];H=row['histories'];actions=row['actions']
    need(len(H)==2 and len(actions)>=2 and len(actions)==len(set(actions)) and
         all(isinstance(a,str) and a.strip() for a in actions),'need two histories and distinct physical skills')
    need(set(q)==set(INTENTS) and all(len(q[k])==2 for k in q) and len(set(four(q)))==4,'four unique phrases')
    need(all(valid_hash(j) for j in four(q)),'use fixed query fingerprints')
    need(H[0]['source']!=H[1]['source'] and H[0]['target']==H[1]['target'],'need different records of the same target')
    need(all(isinstance(row[k],int) and row[k]>0 for k in ('max_bytes','max_calls','max_tokens')),'budget')
    z=Counter({k:0 for k in ['n','hits','paraphrases','L_para','flip','stable_wrong','both_correct',
               'eligible','S_pair','eligible_histories','joint4','overlap_histories','unreachable_histories',
               'common','common_success','cross_eligible','cross_history','eligible_groups','joint8','value_loss_if_merged',
               'bytes','calls','tokens','invalid','oracle','memory_collisions']})
    actual=[];legal=[];wins=[]
    for h in H:
        need(valid_hash(h['source']) and valid_hash(h['memory']),'missing source or memory digest')
        need(type(h['bytes'])==int and 0<h['bytes']<=row['max_bytes'],'memory limit')
        z['bytes']+=h['bytes']
        need(set(h['branches'])==set(INTENTS),'need both goal predicates')
        need(set(h['decisions'])==set(four(q)),'need one decision per phrase')
        sets={};pred={};ok={}
        for k in INTENTS:
            v=h['branches'][k]
            need(set(v)==set(actions) and all(type(t) in [bool,int] and t in (0,1) for t in v.values()),
                 'an unknown physical result cannot be counted as a failed action')
            sets[k]={a for a in actions if v[a]}
            d=[h['decisions'][j] for j in q[k]]
            for c in d:
                need(c['memory']==h['memory'],'a request changed the stored memory')
                for name in ('calls','tokens'):
                    need(type(c[name])==int and 0<=c[name]<=row['max_'+name],'read budget exceeded')
                    z[name]+=c[name]
                need(c['action'] is None or c['action'] in actions,'unknown action')
            pred[k]=[c['action'] for c in d]
            ok[k]=[a in sets[k] for a in pred[k]]
            z['n']+=2;z['hits']+=sum(ok[k]);z['oracle']+=2*bool(sets[k])
            z['invalid']+=pred[k].count(None)
            changed=pred[k][0]!=pred[k][1]
            z['paraphrases']+=1;z['L_para']+=changed;z['flip']+=ok[k][0]!=ok[k][1]
            z['stable_wrong']+=not changed and not any(ok[k])
            z['both_correct']+=all(ok[k])
        actual.append(pred);legal.append(sets);wins.append(ok)
        left,right=map(sets.get,INTENTS)
        if not left or not right:
            z['unreachable_histories']+=1
        elif left&right:
            z['overlap_histories']+=1
            for i,j in itertools.product(range(2),repeat=2):
                z['common']+=1;z['common_success']+=ok['whole'][i] and ok['last'][j]
        else:
            z['eligible_histories']+=1
            z['joint4']+=all(four(ok))
            for i,j in itertools.product(range(2),repeat=2):
                z['eligible']+=1
                z['S_pair']+=ok['whole'][i] and ok['last'][j]
    merged=H[0]['memory']==H[1]['memory']
    z['memory_collisions']=int(merged)
    if merged:need(actual[0]==actual[1],'same memory and phrase must yield the same deterministic action')
    for k in INTENTS:
        x,y=[v[k] for v in legal]
        if x and y and not x&y:
            z['cross_eligible']+=2
            z['value_loss_if_merged']+=2
            z['cross_history']+=sum(wins[0][k][j] and wins[1][k][j] for j in range(2))
    # A group is fully crossed only when each fixed word also requires a change.
    z['eligible_groups']=int(z['cross_eligible']==4 and z['eligible_histories']==2)
    z['joint8']=int(z['eligible_groups']==1 and z['hits']==8)
    signature={k:row[k] for k in ['author','qids','actions','max_bytes','max_calls','max_tokens']}
    signature['histories']=[{k:h[k] for k in ['source','target','branches']} for h in H]
    return z,tuple(v for ok in wins for v in four(ok)),signature
def compare(rows):
    data=defaultdict(dict);totals=defaultdict(Counter);sigs={}
    for r in rows:
        g=r['group'];p=r['policy']
        z,w,sig=audit(r)
        need(g and p and p not in data[g],'duplicated group/policy')
        need(sigs.setdefault(g,sig)==sig,'mismatched actions, goals, sources, questions, authors or budgets')
        totals[p].update(z);data[g][p]=w
    need(data and all(set(d)==set(totals) for d in data.values()),'paired policy coverage incomplete')
    sources=[h['source'] for u in sigs.values() for h in u['histories']]
    need(len(set(sources))==len(sources),'duplicate history across groups')
    pairs=[]
    for a,b in itertools.combinations(sorted(totals),2):
        v=[(i,j) for d in data.values() for i,j in zip(d[a],d[b])]
        up=sum(i and not j for i,j in v);down=sum(j and not i for i,j in v)
        pairs.append(dict(left=a,right=b,n=len(v),left_gain=up,left_harm=down,pp=round(100*(up-down)/len(v),6)))
    return dict(groups=len(data),authors=len({sig['author'] for sig in sigs.values()}),
        scores={p:dict(counts=dict(z),rates=rates(z)) for p,z in totals.items()},comparisons=pairs)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('file',type=Path)
    args=ap.parse_args()
    rows=[json.loads(x) for x in args.file.read_text(encoding='utf-8').splitlines() if x.strip()]
    print(json.dumps(compare(rows),indent=2,sort_keys=True,ensure_ascii=False))
