"""Seal the writers before presenting the query. Explicit choices, no access to scores."""
import time,json,hashlib,sys
from pathlib import Path
from rep_design import *
from stimuli import reveal,dataset,query
R=Path('mech/rep')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):return [json.loads(x)for x in f.read_text().splitlines()]
def run():
    ev=rows(R/'events.jsonl');names=list(METHODS)+['rule','current']
    assert len(ev)==288
    banks={}
    for m in ['gemma','qwen']:
        for labels in LABELS:
            tab={x['text']:x for x in rows(R/('test_'+m)/(labels+'.jsonl'))}
            tab['labels']=labels
            banks[m,labels]=tab
    mf=R/'records.jsonl'
    with mf.open('x')as out:
        for row in ev:
            mem={};ties={};s=row['scene']
            for model in ('gemma','qwen'):
                tab=banks[model,row['letters']]
                rec={a:''for a in names};zero={a:''for a in names}
                for j,w in enumerate(row['sensed']):
                    for i,f in enumerate('bt'):
                        for a,(style,op)in METHODS.items():
                            d=get(style,f,w,op,tab)
                            rec[a]+=sign(d,tiecoin(s,j,i));zero[a]+=str(int(d==0))
                    rec['rule']+=w[0]+w[2][0];rec['current']+='??'
                for a in names:assert len(rec[a].encode())==16
                mem[model]=rec;ties[model]=zero
            out.write(json.dumps(dict(scene=s,records=mem,ties=ties))+'\n')
    sealed=dict(time=time.time(),records=sha(mf),events=sha(R/'events.jsonl'),arms=names,
      banks={str(p):sha(p)for p in sorted(R.glob('test*/*.jsonl'))})
    (R/'sealed.json').write_text(json.dumps(sealed,indent=2))
    states=dataset('panda/public288',288,50183);reveal(states,29489)
    banks={}
    for m,v in [('g',3),('q',0)]:
        lang=Path(f'out/held/{m}sem/language.jsonl')
        assert sha(lang) in (R/'design.lock').read_text()
        banks[m]={r['question']:r['select']for r in rows(lang)if r['version']==v}
    banks['new']={r['question']:r['select']for r in rows(Path('mech/results/test_gemma/lang.jsonl'))}
    assert all(len(b)==96 for b in banks.values())
    qf=R/'decisions.jsonl';total=0
    with qf.open('x') as out:
        for z,row,rec in zip(states,ev,rows(mf),strict=True):
            s=z['scene'];j=z['round']
            assert s==row['scene']==rec['scene'] and z['physical_id']==row['id']
            for d,f,i in itertools.product('LR','BT',range(3)):
                q=query(z,f,d,i,'',True)
                role=2*int(f=='T')+(z['hist'][j][int(f=='T')]^z['end']^'LR'.index(d))
                q2=novel(j,role,i)
                sel={k:bank[q if k!='new'else q2]for k,bank in banks.items()}
                choices={}
                for model in ('gemma','qwen'):
                    M=rec['records'][model]
                    for k,v in sel.items():
                        def act(a):
                            bit=M[a][2*j+v//2]
                            if bit=='?':return 'L'
                            pick='AB'['AB'.index(bit)^(v%2)]
                            return 'LR'[row['current'].index(pick)]
                        choices[model[0]+k]=''.join(map(act,names))
                out.write(json.dumps(dict(scene=s,round=j,target=d,family=f,template=i,q=q,new=q2,
                      truth=role,sel=sel,choices=choices))+'\n')
                total+=1
    assert total==288*12 and sealed['records']==sha(mf)
    (R/'locked_decisions.json').write_text(json.dumps(dict(time=time.time(),sealed=sha(R/'sealed.json'),
        choices=sha(qf),n=total,entry_count=total*len(names)*6),indent=2))
    print('decision seal',total,len(names),sha(qf))
if __name__=='__main__':run()
