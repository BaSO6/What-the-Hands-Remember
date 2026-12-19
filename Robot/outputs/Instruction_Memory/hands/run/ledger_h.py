"""Controlled event-memory experiment. A deterministic pixel extractor and two frozen neural roles.
Evaluate each unique prompt once per backbone. Neither decisions nor writer depend on simulator state.
Uses fixed 1-based digit alternatives and unmodified raw response for a compliance check.
"""
from pathlib import Path
import argparse,itertools,collections,json,hashlib,sys,time,random
from stimuli import dataset,render,reveal,ident
from stimuli import query,sha,digest,truth
from strict_h import test
from sense_h import current,sense
from execute_h import lines,emit,save,hashfile
from language_h import ROLES,sem_prompt,questions
from event_writer import task
ARMS=['short','long','code','current','recent','uniform','only_B','only_T','flip_B','flip_T','rescue_B','rescue_T','model_B','model_T']
def pack(s):
    red,scans=s.split()
    a=red[-1]+scans[5:]
    if len(a)==9:
        # Six flashes plus two delimiters fit eight bytes. Case of first flash stores mark.
        a=(a[1].lower() if a[0]=='B'else a[1])+a[2:]
    assert len(a)==8 and a.count('|')==2
    return a
def pair(event):
    assert len(event)==8
    v=event.split('|')[1]
    assert v in ('AB','BA')
    return (('B'if event[0].islower()else 'A') if event.count('|')==2 and 'sixth_live' in globals() else event[0])+v[0]
def extract(path,n,seed,query_seed,output):
    # Create all histories, capture RGB-derived event records, then choose questions after this file closes.
    if (Path(path)/'sixth_flash').exists():globals()['sixth_live']=True
    output=Path(output);output.mkdir(exist_ok=False,parents=True)
    st=dataset(path,n,seed)
    save(output/'stimulus_config.json',dict(path=str(path),n=n,seed=seed,query_seed=query_seed))
    per=[]
    for z in st:
        im=render(z,'all',2);now=render(z,'current')
        stream=sense(im);arr=current(now)
        per.append(dict(scene=z['scene'],physical_id=z['physical_id'],history=stream,current=arr,history_sha=sha(im),current_sha=sha(now)))
        if z['scene']==0:im.save(output/'history.png');now.save(output/'current.png')
    emit(output/'observations.jsonl',per)
    save(output/'observations.seal',dict(sha256=hashfile(output/'observations.jsonl'),timestamp=time.time()))
    reveal(st,query_seed)
    changes=[]
    for z,r in zip(st,per):
        j=z['round'];test(z)
        obs=dict(scene=z['scene'],round=j+1)
        assert current(render(z,'current'))==r['current']
        for a in ['flip_B','flip_T']:
            im=render(z,a,2);series=sense(im)
            assert [i for i,t in enumerate(series) if t!=r['history'][i]]==[j]
            src=pack(r['history'][j]);dst=pack(series[j])
            if a=='flip_T':assert src.replace('|','')==dst.replace('|','') and src!=dst
            else:assert src[1:]==dst[1:] and src[0]!=dst[0]
            obs[a]=series[j];obs[a+'_sha']=sha(im)
            if z['scene']==0:im.save(output/(a+'.png'))
        changes.append(obs)
    emit(output/'counterfactuals.jsonl',changes)
    print('Captured',n,'RGB histories and',n*2,'paired alternatives. No terminal outcomes accessed.')
EXTRA=['native','bt','tb','two','iso','window']
ARMS+=EXTRA+['two_fix_B','two_fix_T','two_flip_B','two_flip_T','iso_flip_B','iso_flip_T']
def prepare(records,enc,models):
    # All writes take place before the query-round file is opened.
    true=[pack(x) for x in records];coded=[pair(x)for x in true]
    predicted=[enc[x] for x in records]
    masks=lambda xs,k:''.join((x[0]+'?' if k==0 else '?'+x[1])for x in xs)
    out={'short':''.join(predicted),'long':''.join(true).ljust(128),'code':''.join(coded),
        'current':'?'*16,'only_B':masks(coded,0),'only_T':masks(coded,1),
        'recent':true[6]+true[7],'uniform':true[1]+true[5],
        'model_B':masks(predicted,0),'model_T':masks(predicted,1)}
    for k,table in models.items():out[k]=''.join(table[x]for x in records)
    for a,d in out.items():assert len(d.encode('ascii'))==(128 if a=='long' else 16)
    return out
def read(mem,arm,j,role):
    if arm=='long':v=pair(mem[8*j:8*j+8])
    elif arm in ('recent','uniform'):
        idx=(6,7)if arm=='recent' else (1,5)
        v=pair(mem[idx.index(j)*8:idx.index(j)*8+8])if j in idx else '??'
    else:v=mem[j*2:j*2+2]
    digit=v[role//2]
    if digit=='?':return '?'
    return 'AB'['AB'.index(digit)^(role%2)]
def execute(events,enc_dir,lang_dir,version,hold,output):
    if hold:globals()['sixth_live']=True
    else:globals().pop('sixth_live',None)
    events=Path(events);out=Path(output);out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((events/'stimulus_config.json').read_text())
    assert hashfile(events/'observations.jsonl')==json.loads((events/'observations.seal').read_text())['sha256']
    data=lines(events/'observations.jsonl')
    encdata=lines(Path(enc_dir)/'encoder.jsonl')
    enc={x['input']:x['pair']for x in encdata}
    assert len(enc)==len(encdata)==(64 if hold else 32)
    assert all(task(x['input'])==x['prompt'] for x in encdata)
    factor=Path(enc_dir).with_name(Path(enc_dir).name[0]+'factor')
    models={'native':{r['input']:r['output'].strip() if r['output'].strip() in ('AA','AB','BA','BB')else r['pair'] for r in encdata}}
    for v in EXTRA[1:]:
        models[v]={x['input']:x['pair']for x in lines(factor/(v+'.jsonl'))}
        assert set(models[v])==set(enc)
    save(out/'writer_registry.json',dict(short=enc,**models))
    store=[]
    for r in data:
        m=prepare(r['history'],enc,models)
        store.append(dict(scene=r['scene'],m=m,checksums={k:digest(v.encode())for k,v in m.items()}))
    mf=out/'memories.jsonl';emit(mf,store)
    save(out/'sealed.json',dict(t=time.time(),sha256=hashfile(mf),encoder=hashfile(Path(enc_dir)/'encoder.jsonl'),version=version,hold=bool(hold)))
    del store
    stored=lines(mf)
    cf=lines(events/'counterfactuals.jsonl')
    lang=[x for x in lines(Path(lang_dir)/'language.jsonl')if x['version']==version]
    choices={r['question']:r['select'] for r in lang}
    assert len(lang)==len(choices)==96 and set(choices)==set(questions(hold))
    assert all(r['prompt']==sem_prompt(r['question'],version)for r in lang)
    states=dataset(meta['path'],meta['n'],meta['seed'])
    reveal(states,meta['query_seed'])
    assert len(states)==len(data)==len(stored)==len(cf)
    observations={}
    mistakes=collections.Counter();layouts=collections.Counter();old=collections.Counter();rh=collections.Counter()
    for z,r,w,g in zip(states,data,stored,cf):
        s=z['scene'];j=z['round'];m=w['m']
        assert r['scene']==w['scene']==g['scene']==s and r['physical_id']==z['physical_id'] and j+1==g['round']
        assert all(digest(v.encode())==w['checksums'][k]for k,v in m.items())
        assert r['current'][0]==ident(z['end'])
        assert m['code']==''.join(ident(x[0])+ident(x[1])for x in z['hist'])
        layouts[str(z['start'])+str(z['end'])]+=1
        b,t,_,post,_=z['hist'][j]
        old['B']+=int(z['start']==z['end']);old['T']+=int(1^post^z['start']==t^z['end'])
        rh[ident(b)+ident(t)]+=1
        for i,(x,v) in enumerate(zip(m['short'],m['code'])):mistakes['BT'[i%2]]+=int(x!=v)
        for name,bit in [('B',0),('T',1)]:
            f='flip_'+name
            assert pair(pack(g[f]))[bit]!=m['code'][2*j+bit]
            m[f]=m['short'][:2*j]+enc[g[f]]+m['short'][2*j+2:]
            for v in ['two','iso']:
                m[v+'_'+f]=m[v][:2*j]+models[v][g[f]]+m[v][2*j+2:]
            # One additional letter, one shared type tag per condition. Interventions only.
            k=j*2+bit
            m['two_fix_'+name]=m['two'][:k]+m['code'][k]+m['two'][k+1:]
            m['rescue_'+name]=m['short'][:k]+m['code'][k]+m['short'][k+1:]
        results=[]
        for a in ARMS:
            for d,f,i in itertools.product('LR','BT',range(3)):
                q=query(z,f,d,i,('flip_'+a[-1] if 'flip_' in a else a),hold)
                role=choices[q]
                if 'flip_' in a:
                    side='LR'[1-'LR'.index(d)]if f==a[-1]else d
                    assert query(z,f,side,i,'',hold)==q
                who=read(m[a],a,j,role)
                choice='L'if who=='?'else 'LR'[r['current'].index(who)]
                results.append(dict(scene=s,physical_id=z['physical_id'],round=j+1,arm=a,target=d,family=f,template=i,
                 question=q,role=ROLES[role],selected_id=who,writer_invalid=0,reader_invalid=0,output=choice,
                 memory_sha=digest(m[a].encode())))
        assert len(set((x['arm'],x['family'],x['template'],x['target'])for x in results))==12*len(ARMS)
        emit(out/'reads.jsonl',results)
    save(out/'audit.json',dict(n=len(states),model_errors=mistakes,per_family_memory_fields=8*len(states),
       role_accuracy=sum(x['role']==x['select']for x in lang)/96,raw_choice_compliance=sum(x['output'].strip().lower()==(ROLES[x['select']] if version>=3 else str(x['select']+1))for x in lang)/96,
       layouts=layouts,relations=rh,shortcut_counts=old,reading=hashfile(Path(lang_dir)/'language.jsonl')))
    save(out/'closed.json',dict(reads=len(states)*12*len(ARMS),read_sha256=hashfile(out/'reads.jsonl'),
       write_sha256=hashfile(mf),cfg_sha256=hashfile(out/'sealed.json'),finished=time.time()))
    print('Frozen',len(states)*12*len(ARMS),'queries. No simulator outcomes read.')
def score(out,branches):
    from score_h import score as judge
    out=Path(out)
    closed=json.loads((out/'closed.json').read_text())
    for k,f in [('read','reads.jsonl'),('write','memories.jsonl'),('cfg','sealed.json')]:
        assert hashfile(out/f)==closed[k+'_sha256']
    assert len(lines(out/'reads.jsonl'))==closed['reads']
    for dest,src in [('writes.jsonl','memories.jsonl'),('protocol.json','sealed.json')]:
        if not (out/dest).exists():(out/dest).write_bytes((out/src).read_bytes())
    judge(out,branches)
    res=json.loads((out/'summary.json').read_text())
    assert not res['warnings'] and set(ARMS)==set(res['arms'])
if __name__=='__main__':
    opt,*a=sys.argv[1:]
    if opt=='extract':extract(a[0],int(a[1]),int(a[2]),int(a[3]),a[4])
    elif opt=='run':execute(a[0],a[1],a[2],int(a[3]),bool(int(a[4])),a[5])
    elif opt=='score':score(*a)
    else:raise ValueError(opt)
