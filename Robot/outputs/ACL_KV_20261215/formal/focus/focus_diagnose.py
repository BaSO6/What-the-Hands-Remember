"""Descriptive follow-up only. Directly read archived actions and re-count all terminal flags."""
import csv, json, hashlib, math, itertools
from pathlib import Path
import numpy as np

p = Path("formal")
dest = Path("../../outputs/ACL_KV_20261215/formal/focus")
arms = json.loads((p / "focus.json").read_bytes())["arms"]
suites = ['spatial','object','goal','10']
folders = (p/'harchive/closed', p/'harchive/extra_closed', p/'zarchive/corr/closed', p/'recover/closed')

def read(f):
    with (dest / (f+'.csv')).open() as r:
        return list(csv.DictReader(r))

def write(f, items):
    tmp=dest/(f+'.tmp')
    with tmp.open('w') as h:
        writer=csv.DictWriter(h,fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)
    tmp.replace(dest/(f+'.csv'))

def raw():
    files=sorted(f for d in folders for f in d.glob('*_?_?_*.json') if f.stem.split('_',3)[3] in arms)
    assert len(files)==len({f.name for f in files})==800
    return files

def main():
    assert all((dest/(s+'.csv')).exists() for s in ['rates','paired','batches','decisions','tasks','episodes'])
    decision={r['uid']: r for r in read('decisions')}
    batches={r['batch']: r for r in read('batches')}
    assert len(batches)==800 and len(decision)==2000
    files={f.stem: f for f in raw()}
    assert set(files)==set(batches)
    history=[]
    rows=[]
    for s,t,g in itertools.product(suites,range(10),range(5)):
        data={}
        for m in arms:
            k=f'{s}_{t}_{g}_{m}'
            b=files[k].read_bytes()
            assert hashlib.sha256(b).hexdigest()==batches[k]['hash']
            data[m]=json.loads(b)
        assert all(d['init']==data['full']['init'] for d in data.values())
        for j in range(10):
            uid=f'{s}_{t}_{g*10+j:02}'
            baseline=data['full']['history'][j]
            flags={m:int(bool(d['history'][j][-1][3])) for m,d in data.items()}
            assert all(flags[m]==int(decision[uid][m]) for m in arms)
            rows.append((s,t,uid,flags))
            for m in arms[1:]:
                curr=data[m]['history'][j]
                n=min(len(curr),len(baseline))
                count=next((idx for idx,(a,b) in enumerate(zip(baseline,curr)) if a[1]!=b[1]),n)
                history.append(dict(uid=uid,suite=s,task=t,method=m,first_token_set_equal=int(curr[0][0]==baseline[0][0]),
                    first_command_equal=int(curr[0][1]==baseline[0][1]),common_command_steps=count,
                    available_steps=n,bf16_success=flags['full'],candidate_success=flags[m]))
    rates=read('rates')
    assert len(rates)==20
    for r in rates:
        a=[flags[r['method']] for s,t,uid,flags in rows if r['suite'] in (s,'all')]
        assert len(a)==int(r['n']) and sum(a)==int(r['hits']) and math.isclose(sum(a)/len(a),float(r['rate']))
    audit=[]
    for r in read('paired'):
        m=r['reference']
        diff=[f['Correct3']-f[m] for _,_,_,f in rows]
        assert (diff.count(1),diff.count(-1),diff.count(0))==tuple(int(r[k]) for k in ('wins','losses','ties'))
        assert math.isclose(sum(diff)/2000,float(r['delta']))
        by=np.array(diff).reshape(4,10,50).sum(-1)
        # All suites retain one quarter of the weight if a task is removed.
        loo=[np.mean([np.delete(row,t).mean() if i==s else row.mean() for i,row in enumerate(by)])/50 for s,t in itertools.product(range(4),range(10))]
        rng=np.random.default_rng(20261217)
        draws=sum(rng.choice(a,size=(10000,10)).sum(1) for a in by)/2000
        conf=np.quantile(draws,[.025,.975,.0125,.9875])
        assert np.allclose(conf,[float(r[k]) for k in ['low95','high95','low975','high975']],rtol=0,atol=1e-12)
        audit.append(dict(reference=m,delta=sum(diff)/2000,tasks_improved=int((by>0).sum()),tasks_tied=int((by==0).sum()),
                    tasks_declined=int((by<0).sum()),omit_long_task9=loo[-1],leave_one_task_min=min(loo),leave_one_task_max=max(loo)))
    summary=[]
    for m in arms[1:]:
        for suit in ['all',*suites]:
            a=[r for r in history if r['method']==m and suit in ('all',r['suite'])]
            both=sum(r['bf16_success'] and r['candidate_success'] for r in a)
            only0=sum(r['bf16_success'] for r in a)-both
            onlym=sum(r['candidate_success'] for r in a)-both
            b=[r for r in a if r['available_steps']>=5]
            summary.append(dict(method=m,suite=suit,n=len(a),first_ids_equal=sum(r['first_token_set_equal'] for r in a),
                                first_commands_equal=sum(r['first_command_equal'] for r in a),
                                five_commands_equal=sum(r['common_command_steps']>=5 for r in b),eligible5=len(b),
                                both_succeed=both,bf16_only=only0,candidate_only=onlym,both_fail=len(a)-both-only0-onlym))
    write('diagnostic_records',history)
    write('command_agreement',summary)
    write('task_sensitivity',audit)
    print('Recount passed on 800 files, 8000 outcomes, 3 paired distributions, 6000 paired command histories.')

if __name__=='__main__':
    main()
