"""Offline-only re-extraction in the original E1 public model environment.
Produces REPLAY features only. No per-call native KV claim or acceptance change."""
import json,math,importlib.metadata,importlib.util,sys,os,traceback
from pathlib import Path
from freeze import sha,read,write,torch,np,time
from extract import entries
def source_check(raw):
    assert sha(raw/'E1_FREEZE.json')=='087fc355a59076d031bc70c663bb0ff582e262fc60b20a412c297628548bc955'
    pre=raw/'runs/preflight/environment.json'
    assert sha(pre)=='d64877142b53a70390df8d4237bb874ca57a91237b133ff8b5ba899d2358c749'
    for name,h in read(raw/'E1_FREEZE.json')['code_sha256'].items():assert sha(raw/name)==h
    return read(pre)
def check(raw):
    spec=source_check(raw);versions={};issues=[]
    for name,v in spec['versions'].items():
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='MISSING'
        if versions[name]!=v:issues.append(name)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():issues.append('CUDA_BF16')
    n=0
    for path,ref in spec['assets'].items():
        p=Path(path)
        if not p.is_file() or p.stat().st_size!=ref['bytes'] or sha(p)!=ref['sha256']:issues.append(p.name)
        else:n+=1
    return dict(ready=not issues,versions=versions,unmet=issues,assets_matched=n,assets_required=len(spec['assets']))
def environment(raw,out,sim=False):
    assert __debug__,'Requires safety and source assertions'
    status=check(raw);write(out/'preflight.json',status)
    if not status['ready']:raise RuntimeError('Original environment not matched. See preflight.json.')
    os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYOPENGL_PLATFORM='osmesa',MUJOCO_GL='osmesa',WANDB_MODE='disabled')
    def load(name):
        spec=importlib.util.spec_from_file_location(name,raw/(name+'.py'))
        mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
    sys.dont_write_bytecode=True
    e=load('e0');load('e0_r2').install()
    e.ROOT=out;os.environ['LIBERO_CONFIG_PATH']=str(out/'libero_config')
    if sim:
        e.configure()
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        tf.config.threading.set_inter_op_parallelism_threads(2);tf.config.threading.set_intra_op_parallelism_threads(2)
    return e
def verify(pred,row):
    assert pred['input_ids_sha']==row['input_ids_sha'] and pred['pixel_tensor_sha']==row['pixel_tensor_sha']
    for k,j in [('raw','raw_action'),('action','action'),('tokens','token_ids')]:assert np.array_equal(pred[k],row[j]),(k,row['tick'])
def captured(policy,frame,language,predict=None):
    lm=policy.model.language_model;hs=[];ks=[];vs=[];lengths=[]
    vis=[]
    # Same 4 x 4 spatial grid of pretrained projector tokens for every comparator.
    def vis_hook(mod,inputs,out):
        assert out.ndim==3 and out.shape[0]==1
        m=math.isqrt(out.shape[1]);assert m*m==out.shape[1] and m%4==0
        t=out.detach().reshape(4,m//4,4,m//4,-1).float().mean((1,3))
        vis.append(t.clone())
    def norm_hook(mod,inputs,out):hs.append(out[0,-1].detach().clone())
    def lm_hook(mod,inputs,out):
        cache=out.past_key_values
        assert cache is not None
        k,v=cache[-1][:2]
        assert k.ndim==v.ndim==4 and k.shape==v.shape and k.shape[0]==1
        ks.append(k[0,:,-1,:].detach().clone());vs.append(v[0,:,-1,:].detach().clone())
        lengths.append(k.shape[-2])
    h2=policy.model.projector.register_forward_hook(vis_hook)
    h0=lm.model.norm.register_forward_hook(norm_hook)
    h1=lm.register_forward_hook(lm_hook)
    try:pred=(predict or policy.predict)(frame,language)
    finally:h1.remove();h0.remove();h2.remove()
    assert len(vis)==1
    assert len(hs)==len(ks)==len(vs)==7 and np.all(np.diff(lengths)==1)
    x=dict(visual=vis[0],hidden=torch.stack(hs),replay_k=torch.stack(ks),replay_v=torch.stack(vs))
    assert all(torch.isfinite(v).all().item() for v in x.values())
    return pred,{k:v.float().cpu().numpy() for k,v in x.items()},lengths
def replay(raw,out):
    out.mkdir(exist_ok=False);start=time.perf_counter();context={};count=0
    try:
        e=environment(raw,out);policy=e.Policy();files={}
        for w,folder,logs,images in entries(raw):
            lang=read(folder/'world.json')['language'];window=[]
            for frame,row in zip(images,logs[-8:]):
                context=dict(world=w['world'],tick=row['tick'])
                off=policy.predict(frame,lang);verify(off,row)
                on,x,clock=captured(policy,frame,lang);verify(on,row)
                assert np.array_equal(off['raw'],on['raw'])
                window.append(x);count+=1
                with (out/'checks.jsonl').open('a') as f:
                    f.write(json.dumps(dict(**context,cache_lengths=clock,off_s=off['seconds'],on_s=on['seconds'],exact=True))+'\n')
            np.savez_compressed(out/(w['world']+'.npz'),**{k:np.stack([z[k] for z in window]) for k in window[0]})
            files[w['world']]=sha(out/(w['world']+'.npz'))
        assert count==320 and policy.calls==640 and len(files)==40
        write(out/'receipt.json',dict(status='EXACT_REPLAY_ONLY',native_accepted=False,terminal_check=False,
            hashes=files,visual="4x4 spatial means of projected visual tokens",calls=policy.calls,n_input_pairs=count,seconds=time.perf_counter()-start,source='last decoder norm, actual last-layer returned cache slice for each of 7 prediction steps. Eight separate external calls.'))
    except Exception:
        write(out/'incomplete.json',dict(status='BLOCKED',last=context,verified_pairs=count,native_accepted=False,error=traceback.format_exc()));raise
if __name__=='__main__':replay(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
