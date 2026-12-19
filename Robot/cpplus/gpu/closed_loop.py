"""DEV-only new-initialization validation. Share only identical actions and continuations. Include the frozen full-menu systems."""
from fresh import *
from core import csvout
from vla_replay import source_check
from native import cap,torch

SYSTEMS=['NOOP','Z_NEG','Current_S_z','GRU1s1729_W_z','GRU8s1729_W_z','GRU8mean_W_z','GRU8s2718_W_z','GRU8s3141_W_z','History_J_full','GRU8s1729_W_full']
def decide(record):
    if record is None:return {k:'NOOP' for k in SYSTEMS}
    d={k:record['choices'][k] for k in SYSTEMS[2:]}
    d.update(NOOP='NOOP',Z_NEG=('Z_NEG' if record['feasible'][6] else 'NOOP'))
    assert all(v in A and record['feasible'][list(A).index(v)] for v in d.values())
    return d
def plan(raw):
    source_check(raw)
    assert sha(ROOT/'frozen/deploy.npz')=='8701ebab6d381f53297c6354e5395431177b7c4f1c231bb4a661f86363f7aaf4'
    assert sha(ROOT/'frozen/fresh_manifest.csv')=='cd69e031ff316403260b561648e96350332c801d66b6837abfe2d7469d50dbba'
    batch=manifest(ROOT/'frozen')[:40]
    assert set(r['block'] for r in batch)=={1,2}
    assert all(sum(r['task']==j for r in batch)==4 for j in range(10))
    assert not set(r['seed'] for r in batch)&set(r['seed'] for r in read(raw/'E1_FREEZE.json')['worlds'])
    return batch
def audit(raw):
    models=Selector(ROOT/'frozen');batch=plan(raw)
    n=0
    for w,folder,seq,fr in entries(raw):
        s=Stream(w['task'],models)
        for r in seq:s.add(r['proprio'],r['action'])
        rr=s.record;assert rr['tick']==seq[-1]['tick'] and rr['commanded']==read(folder/'menu.json')['commanded']
        d=decide(rr);n+=1
        for k in SYSTEMS[2:]:
            score=rr['scores'][k.rsplit('_',1)[0]]
            if k.endswith('_full'):
                assert d[k]==A[np.round(np.array(score)-score[0],12).argmax()]
                continue
            assert d[k]==('Z_NEG' if round(score[6]-score[0],12)>0 else 'NOOP')
    assert n==40
    return dict(status='OFFLINE_INTERFACES_ONLY',prefixes=n,systems=SYSTEMS,manifest=len(batch),new_episodes=0)
def one_world(e,policy,models,w,folder,seen,tap=False):
    folder.mkdir();traces={};base_rec=None;taps=[]
    paths=['NOOP','NOOP_REPEAT']
    for path in paths:
        env,task,bddl=e.make_env(w['task'],w['seed']);obs,ini=e.initialize(env,w['seed'])
        h=e.array_hash(ini)
        if path=='NOOP':
            assert h not in seen;seen.add(h);initial=h
            np.save(folder/'initial_state.npy',ini);write(folder/'world.json',dict(**w,initial_sha=h,language=task.language))
        else:assert h==initial
        class Watch:
            def __init__(self):self.obs=obs
            def __getattr__(self,k):return getattr(env,k)
            def step(self,cmd):
                o=env.step(cmd);self.obs=o[0];return o
        watcher=Watch();stream=Stream(w['task'],models);old=policy.predict
        def evaluate(pixels,language):
            tick=len(stream.action)
            if tap and path=='NOOP_REPEAT' and base_rec is not None and base_rec['tick']-7<=tick<=base_rec['tick']:
                pred,x=cap(policy,pixels,language,fn=old)
                dst=folder/f'on_path_{tick}.pt'
                torch.save(x,dst)
                taps.append((tick,dst.name,sha(dst)))
            else:pred=old(pixels,language)
            o=watcher.obs
            pr=np.concatenate([o['robot0_eef_pos'],o['robot0_eef_quat'],o['robot0_gripper_qpos']])
            rec=stream.add(pr,pred['action'])
            if rec is not None:
                # This write precedes the environment step at t. The path never reads outcome files.
                predfile=folder/(path+'_pre.json')
                saved=dict(tick=rec['tick'],scores=rec['scores'],systems=decide(rec),feasible=rec['feasible'],commanded=rec['commanded'],input_image=e.array_hash(pixels))
                write(predfile,saved);(folder/(path+'_pre.sha256')).write_text(sha(predfile))
                if path!='NOOP':assert saved==read(folder/'NOOP_pre.json')
                if path not in ('NOOP','NOOP_REPEAT'):
                    k=list(A).index(path)
                    assert rec['feasible'][k] and path in saved['systems'].values()
                    pred['action']=np.array(rec['commanded'][k])
            return pred
        policy.predict=evaluate
        try:rows,_=e.rollout(policy,watcher,task,obs,folder,path,history=(path=='NOOP'))
        finally:policy.predict=old;env.close()
        assert rows and (rows[-1]['success'] or len(rows)==e.CFG['max_policy_steps'])
        traces[path]=rows
        if path=='NOOP':
            base_rec=stream.record
            chosen=set(decide(base_rec).values())
            paths.extend(str(v) for v in A[1:] if v in chosen)
            if base_rec is None:assert rows[-1]['success'] and len(rows)<=99
        else:
            assert (base_rec is None)==(stream.record is None)
            if path=='NOOP_REPEAT':
                receipt=e.compare(traces['NOOP'],rows)
            else:
                t=base_rec['tick'];b=traces['NOOP']
                assert stream.record['tick']==t and len(rows)>t
                receipt=e.compare(b[:t],rows[:t])
                for k in ('raw_camera_sha','image_sha','input_ids_sha','pixel_tensor_sha','token_ids','raw_action','tick','physical_step'):
                    assert rows[t][k]==b[t][k],k
                for k in ('state','proprio'):assert np.allclose(rows[t][k],b[t][k],rtol=0,atol=1e-10)
                assert rows[t]['action']==base_rec['commanded'][list(A).index(path)]
            write(folder/(path+'_match.json'),receipt);assert receipt['pass']
    for path in traces:
        if base_rec is not None:
            assert sha(folder/(path+'_pre.json'))==(folder/(path+'_pre.sha256')).read_text()
    if tap and base_rec is not None:
        assert [j[0] for j in taps]==list(range(base_rec['tick']-7,base_rec['tick']+1))
        write(folder/'on_path.json',dict(taps=taps,terminal_noop_match=True,duplicate_tensor_check=False,source='actual attention, indices 15 and 23, hold pending duplicate checks'))
    actions=decide(base_rec);base=int(traces['NOOP'][-1]['success'])
    decisions=[]
    for sysname in SYSTEMS:
        op=actions[sysname];final=int(traces[op][-1]['success'])
        decisions.append(dict(**w,method=sysname,tick=None if base_rec is None else base_rec['tick'],choice=op,Y0=base,Y=final,R=int(final>base),H=int(final<base),U=(1+base)*(final-base),calls=len(traces[op]),physical_steps=len(traces[op])+e.CFG['warmup_steps']))
    write(folder/'paired.json',decisions);return decisions
def run(raw,out,tap=False):
    out.mkdir(exist_ok=False);stage='preflight';start=time.perf_counter()
    try:
        worlds=plan(raw);write(out/'manifest.json',worlds)
        seen={read(f)['initial_sha'] for f in raw.glob('runs/e1_dev40_*/*_t??/world.json')}
        assert len(seen)==40
        e=environment(raw,out,True);policy=e.Policy();models=Selector(ROOT/'frozen')
        allrows=[]
        for w in worlds:
            stage=w['world'];allrows.extend(one_world(e,policy,models,w,out/stage,seen,tap))
            write(out/'progress.json',dict(last=stage,verified_worlds=len(seen)-40,calls=policy.calls))
        assert len(seen)==80 and len(allrows)==40*len(SYSTEMS)
        csvout(out/'paired.csv',allrows);result=[]
        for sc in ['all','no02']:
            for name in SYSTEMS:
                z=[r for r in allrows if r['method']==name and (sc=='all' or r['task']!=2)]
                n=len(z);R=sum(r['R'] for r in z);H=sum(r['H'] for r in z);d=R-H
                result.append(dict(scope=sc,method=name,n=n,base=sum(r['Y0'] for r in z),success=sum(r['Y'] for r in z),R=R,H=H,delta=d,U=R-2*H,delta_pp=100*d/n,calls=sum(r['calls'] for r in z),technical=bool(100*d/n>=5 and R>2*H and H<=1),old_goal=bool(R>=3 and H<=1 and d>=2)))
        for item in result:
            dep=next(q for q in result if q['scope']=='no02' and q['method']==item['method'])
            item['full_and_positive_without02']=bool(item['scope']=='all' and item['technical'] and dep['delta']>0 and dep['U']>0)
        csvout(out/'summary.csv',result)
        per_task=[]
        for task in range(10):
            for method in SYSTEMS:
                rr=[q for q in allrows if q['task']==task and q['method']==method]
                per_task.append(dict(task=task,method=method,**{k:sum(z[k] for z in rr) for k in ['Y0','Y','R','H','U','calls','physical_steps']}))
        csvout(out/'per_task.csv',per_task)
        write(out/'status.json',dict(status='COMPLETE',tap=tap,n=40,new_policy_calls=policy.calls,elapsed_s=time.perf_counter()-start))
    except Exception:
        write(out/'failed.json',dict(stage=stage,error=traceback.format_exc()));raise
if __name__=='__main__':
    raw=Path(sys.argv[2]).resolve()
    if sys.argv[1]=='audit':print(json.dumps(audit(raw)))
    elif sys.argv[1] in ('run','tap'):run(raw,Path(sys.argv[3]).resolve(),sys.argv[1]=='tap')
    else:raise ValueError('audit, run or tap only')
