"""E1 audited baseline to input-only E2 panel. Usage: python extract.py RAW NEW_DIR"""
from pathlib import Path
import numpy as np, json, hashlib, sys, time
from menu import make_menu,trigger

def sha(x):
    a=np.ascontiguousarray(x)
    return hashlib.sha256(str((a.shape,a.dtype.str)).encode()+a.tobytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def frames_to_rgb(fr):
    return fr.reshape(-1,8,28,8,28,3).mean((2,4)).reshape(len(fr),-1)/255
def entries(root):
    frozen=read(root/'E1_FREEZE.json')
    assert len(frozen['worlds'])==40
    for w in frozen['worlds']:
        folder,=list((root/'runs').glob('e1_dev40_*/'+w['world']))
        assert read(folder/'world.json')['world']==w['world']
        actions=[]; logs=[]
        with (folder/'A_native.jsonl').open() as f:
            for tick,line in enumerate(f):
                row=json.loads(line); assert row['tick']==tick
                logs.append({k:row[k] for k in ('tick','proprio','raw_action','action','token_ids','image_sha','pixel_tensor_sha','input_ids_sha')})
                if trigger(tick,actions):break
                actions.append(row['action'])
        assert trigger(tick,actions) and len(logs)>=8
        with np.load(folder/'A_native_external_history.npz',allow_pickle=False) as f:
            fr=f['images'][tick-7:tick+1].copy()
        assert fr.shape==(8,224,224,3) and all(sha(t)==r['image_sha'] for r,t in zip(logs[-8:],fr))
        yield w,folder,logs,fr

def extract(root,out):
    out.mkdir(exist_ok=False)
    t0=time.perf_counter()
    panel=[]; timing=[]; logsall=[]; manifest=[]; language={}; initial=set()
    for w,folder,logs,fr in entries(root):
        t=logs[-1]['tick']; short=logs[-8:]; logsall.append(logs)
        info=read(folder/'world.json'); language[w['task']]=info['language'];initial.add(info['initial_sha'])
        menu=make_menu(short[-1]['action']); ref=read(folder/'menu.json')
        assert menu['rho']==.05 and menu['feasible'].all()
        for k in ('commanded','action_ids','controller_limited','feasible'):assert np.array_equal(menu[k],ref[k])
        row=dict(world=w['world'],task=w['task'],seed=w['seed'],clock=t,cmd=menu['commanded'])
        for k in ('proprio','raw_action','action','token_ids'):
            row[k]=np.array([r[k] for r in short])
        replay=row['raw_action'].copy();replay[:,-1]=-np.sign(2*replay[:,-1]-1)
        assert np.array_equal(replay,row['action'])
        start=time.perf_counter()
        row['rgb']=frames_to_rgb(fr)
        timing.append(time.perf_counter()-start)
        panel.append(row)
        manifest.extend(dict(world=w['world'],**{k:r[k] for k in ('tick','image_sha','input_ids_sha','pixel_tensor_sha','token_ids')}) for r in short)
    assert len(initial)==40 and len(language)==10
    a={k:np.array([r[k] for r in panel]) for k in panel[0]}
    np.savez_compressed(out/'inputs.npz',**a)
    (out/'input_hashes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in manifest))
    (out/'language.json').write_text(json.dumps(language,indent=2))
    # Cross-world empirical token dictionary, for auditing only. Unseen tokens are not extrapolated.
    misses=[]; num=0; whole=0
    for i in range(len(panel)):
        lookup={}
        for j,seq in enumerate(logsall):
            if j==i:continue
            for r in seq:
                for axis,pair in enumerate(zip(r['token_ids'],r['raw_action'])):
                    tok,value=pair
                    assert lookup.setdefault((axis,tok),value)==value
        for r in logsall[i][-8:]:
            valid=True
            for axis,(tok,val) in enumerate(zip(r['token_ids'],r['raw_action'])):
                if (axis,tok) not in lookup:
                    misses.append([str(a['world'][i]),r['tick'],axis,tok]);valid=False
                else:
                    num+=1;assert lookup[axis,tok]==val
            whole+=int(valid)
    result=dict(n_unique_initial_sha=len(initial),frames=320,logged_gripper_postprocess_exact=320,menu_exact=40,
                crossworld_seen_token_axis_exact=num,unseen_token_axis_count=len(misses),unseen=misses,all7_known_calls=whole,
                rgb8_ms_p50_p95=(1000*np.percentile(timing,[50,95])).tolist(),
                elapsed_seconds=time.perf_counter()-t0,vla_forward_calls=0,
                note='Only log-level reconstruction. No forward pass or hidden state/KV certified.')
    (out/'extraction.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='unseen'})
if __name__=='__main__':extract(Path(sys.argv[1]),Path(sys.argv[2]))
