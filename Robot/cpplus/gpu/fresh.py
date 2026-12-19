"""New DEV block, never an E1 rerun. Score before applying the nominal command.
Requires the matched original environment, separate new output path per block."""
from pathlib import Path
import json,csv,sys,traceback
import numpy as np
from score import Selector,sha,read,write,ROOT,A,time
from menu import trigger,make_menu
from vla_replay import environment
from extract import entries
def manifest(folder):
    f=folder/'fresh_manifest.csv'
    assert sha(f)==read(folder/'plan.json')['manifest_sha256']
    rows=[dict(world=r['world'],task=int(r['task']),seed=int(r['seed']),block=int(r['block'])) for r in csv.DictReader(f.open())]
    assert len(set(r['seed'] for r in rows))==120 and len(rows)==120
    return rows
class Stream:
    def __init__(self,task,reader):
        self.task=task;self.reader=reader;self.action=[];self.prop=[];self.record=None
    def add(self,pr,cmd):
        t=len(self.action)
        hit=self.record is None and trigger(t,self.action)
        self.action.append(np.array(cmd).copy());self.prop.append(np.array(pr).copy())
        if not hit:return None
        start=time.perf_counter();menu=make_menu(cmd)
        d=self.reader.score(self.task,t,self.prop[-8:],self.action[-8:])
        self.record=dict(tick=t,**d,feasible=menu['feasible'].tolist(),commanded=menu['commanded'].tolist(),cpu_s=time.perf_counter()-start)
        return self.record
def dry(raw):
    reader=Selector(ROOT/'frozen');n=0;calls=0
    f=manifest(ROOT/'frozen')
    old=read(raw/'E1_FREEZE.json')['worlds']
    assert not {r['seed'] for r in f}&{r['seed'] for r in old}
    for w,folder,logs,images in entries(raw):
        stream=Stream(w['task'],reader)
        for row in logs:
            calls+=1;r=stream.add(row['proprio'],row['action'])
        assert r and r['tick']==logs[-1]['tick'] and r['commanded']==read(folder/'menu.json')['commanded']
        assert all(r['feasible'][list(A).index(c)] for c in r['choices'].values())
        n+=1
    assert n==40
    print(json.dumps(dict(dry=True,existing_prefixes=n,logged_calls=calls,forward_calls=0,fresh_worlds_run=0,manifest_rows=len(f))))
def take(raw,out,block):
    assert 1<=block<=6
    out.mkdir(exist_ok=False);stage='preflight';w={}
    try:
        e=environment(raw,out,True);p=e.Policy();reader=Selector(ROOT/'frozen')
        worlds=[r for r in manifest(ROOT/'frozen') if r['block']==block]
        assert len(worlds)==20
        write(out/'manifest.json',worlds);write(out/'model.json',read(ROOT/'frozen/plan.json'))
        seen={read(o)['initial_sha'] for o in raw.glob('runs/e1_dev40_*/*_t??/world.json')}
        assert len(seen)==40
        for w in worlds:
            stage='baseline';folder=out/w['world'];folder.mkdir()
            def init():
                env,task,bddl=e.make_env(w['task'],w['seed']);obs,ini=e.initialize(env,w['seed'])
                return env,task,obs,ini
            env,task,obs,ini=init();h=e.array_hash(ini);assert h not in seen;seen.add(h)
            np.save(folder/'initial_state.npy',ini)
            write(folder/'world.json',dict(**w,initial_sha=h,language=task.language))
            stream=Stream(w['task'],reader);original=p.predict
            class Watch:
                def __init__(self):self.obs=obs
                def __getattr__(self,k):return getattr(env,k)
                def step(self,cmd):
                    o=env.step(cmd);self.obs=o[0];return o
            watcher=Watch()
            def watch(pixels,lang):
                pred=original(pixels,lang);o=watcher.obs
                pr=np.concatenate([o['robot0_eef_pos'],o['robot0_eef_quat'],o['robot0_gripper_qpos']])
                r=stream.add(pr,pred['action'])
                if r is not None:
                    write(folder/'predictions_pre_outcome.json',r)
                    (folder/'prediction.sha256').write_text(sha(folder/'predictions_pre_outcome.json'))
                return pred
            p.predict=watch
            try:base,_=e.rollout(p,watcher,task,obs,folder,'A_native',history=True)
            finally:p.predict=original;env.close()
            y0=int(base[-1]['success']);res={'NOOP':y0}
            if stream.record is None:
                assert y0==1 and len(base)<=99
                write(folder/'evaluation.json',dict(y0=y0,trig=False,all_choices='NOOP',reason='native terminal'));continue
            rec=stream.record;t=rec['tick']
            assert sha(folder/'predictions_pre_outcome.json')==(folder/'prediction.sha256').read_text()
            branches=[('NOOP',0),('NOOP_REPEAT',0)]+[(str(c),i) for i,c in enumerate(A) if i and rec['feasible'][i]]
            for name,j in branches:
                stage=name;env,task,obs,initial=init();assert e.array_hash(initial)==h
                tick=[0]
                def pulse(pixels,language):
                    pred=original(pixels,language)
                    if tick[0]==t:
                        assert np.array_equal(pred['action'],base[t]['action'])
                        assert np.array_equal(pred['tokens'],base[t]['token_ids'])
                        assert e.array_hash(pixels)==base[t]['image_sha']
                        assert pred['input_ids_sha']==base[t]['input_ids_sha'] and pred['pixel_tensor_sha']==base[t]['pixel_tensor_sha']
                        pred['action']=np.asarray(rec['commanded'][j])
                    tick[0]+=1;return pred
                p.predict=pulse
                try:rows,_=e.rollout(p,env,task,obs,folder,name)
                finally:p.predict=original;env.close()
                check=e.compare(base,rows) if not j else e.compare(base[:t],rows[:t])
                write(folder/(name+'_integrity.json'),check)
                assert check['pass'] and len(rows)>t
                assert all(np.allclose(rows[t][k],base[t][k],rtol=0,atol=1.e-10) for k in ['state','proprio'])
                assert rows[t]['action']==rec['commanded'][j] and rows[t]['raw_action']==base[t]['raw_action']
                assert rows[t]['raw_camera_sha']==base[t]['raw_camera_sha']
                if j==0:assert len(rows)==len(base) and int(rows[-1]['success'])==y0
                res[name]=int(rows[-1]['success'])
            scores={k:dict(choice=c,Y=res[c],R=(1-y0)*res[c],H=y0*(1-res[c]),U=(1+y0)*(res[c]-y0)) for k,c in rec['choices'].items()}
            write(folder/'evaluation.json',dict(y0=y0,trig=True,observed=res,scores=scores))
        write(out/'status.json',dict(status='complete',calls=p.calls,worlds=len(worlds)))
    except Exception:
        write(out/'status.json',dict(stage=stage,world=w,status='incomplete',reason=traceback.format_exc()));raise
if __name__=='__main__':
    if sys.argv[1]=='dry':dry(Path(sys.argv[2]).resolve())
    elif sys.argv[1]=='run':take(Path(sys.argv[2]).resolve(),Path(sys.argv[3]).resolve(),int(sys.argv[4]))
    else:raise ValueError('expected dry or run')
