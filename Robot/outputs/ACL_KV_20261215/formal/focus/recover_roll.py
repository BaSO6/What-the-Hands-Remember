"""Fixed LIBERO starts in equal-size batches. Uses native greedy steps and prefill-only KV treatment."""
import sys,os,time,traceback,json,numpy as np,multiprocessing as mp,fcntl
from pathlib import Path
from scene import root,make,begin,check,e0,setup
from ordered import begin
import paired_dev as lib

B=10
def worker(c):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    env=None;prev=None
    try:
        while True:
            x=c.recv()
            if x is None:break
            if isinstance(x,tuple):
                s,t,i=x
                file=root/'scene'/f'{s}_{t}_{i:02}.npz'
                if env is None or prev!=(s,t):
                    if env is not None:env.close()
                    env,task,states=make(s,t,'front');prev=(s,t)
                with np.load(file) as r:
                    obs=begin(env,states[i],r)
                    check(env,obs,states,i,r,True)
                    im=e0.image(obs)
                    c.send((im,task.language,i,str(r['initial']),str(r['image_sha']),str(r['body']),env.get_sim_state().copy()))
            else:
                obs,r,d,_=env.step(x)
                c.send((None if d else e0.image(obs),float(r),bool(d),obs['robot0_eef_pos'].copy()))
    except EOFError:pass
    except Exception:c.send({'error':traceback.format_exc()})
    finally:
        if env is not None:env.close()
def main():
    import torch
    s,m=sys.argv[1:3]
    dest=root/'recover'/'closed'
    dest.mkdir(exist_ok=True)
    assert m in json.loads((root/'corr.json').read_text())['arms']
    setup(s);e0.seed_all(7);torch.backends.cuda.matmul.allow_tf32=False
    ctx=mp.get_context('spawn');cs=[];ps=[]
    try:
        for j in range(B):
            a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(b,),daemon=True);p.start();b.close();cs.append(a);ps.append(p)
        model=e0.Policy();lib.Path=lambda x:dest if x=='batch_dev' else Path(x)
        if m=='KVTuner_search':
            from closed_public import compressor
            compressor(model,True)
        elif m!='full':
            from corr_attach import attach
            attach(model,m,s)
        with torch.inference_mode():
            assert s=='10' and m=='Correct3'
            prev=json.loads((root/'recover/10_9_0_Correct3.json').read_bytes())
            data=[dict(np.load(root/'scene'/f'10_9_{j:02}.npz'))for j in range(10)]
            actions,ids,bytes0,sec=lib.predict(model,[a['img'] for a in data],str(data[0]['lang']),m)
            assert np.array_equal(ids,[a[0][0]for a in prev['history']]) and np.array_equal(actions,[a[0][1]for a in prev['history']])
            assert bytes0==prev['cost'][0]
            print('MATCH Correct3 10_9_0',bytes0,10,flush=True)
            for t in [9]:
                for g in range(1,50//B):
                    name=f'{s}_{t}_{g}_'+m
                    fp=dest/(name+'.json')
                    if fp.exists():continue
                    with (dest/(name+'.lock')).open('a') as f:
                        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:continue
                        if fp.exists():continue
                        while not all((root/'scene'/f'{s}_{t}_{i:02}.npz').exists() for i in range(g*B,g*B+B)):time.sleep(5)
                        r=lib.episode_batch(model,cs,s,t,g,m,False)
                        assert len(r['init'])==B and [a[0] for a in r['init']]==list(range(g*B,g*B+B))
                        assert len(set(r['cost']))==1 and (16*r['cost'][0])%(32*2*4096*2)==0
                        print('checked',name,time.time(),round(r['wall'],2),flush=True)
    finally:
        for c in cs:
            try:c.send(None)
            except (BrokenPipeError,EOFError):pass
        for p in ps:p.join(12)
if __name__=='__main__':main()
