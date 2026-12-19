"""E07 pilot: physical outcome of candidate actions from the same checkpoint.

Risk here is a deterministic branch outcome under a fixed continuation policy.
Oracle reweighting is reported only as an offline bound, never deployed evidence.
"""
import argparse,json,time
from runtime import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source-run',required=True);ap.add_argument('--run',required=True)
    ap.add_argument('--limit',type=int,default=3);ap.add_argument('--step',type=int,default=40)
    ap.add_argument('--horizon',type=int,default=180);args=ap.parse_args()
    out=ROOT/'runs'/args.run;out.mkdir(parents=True,exist_ok=True)
    if (out/'run.json').exists():raise ValueError('Use new run id')
    write_json(out/'run.json',{'arguments':vars(args),'experiment_ids':['E07'],
        'code_sha256':source_hashes(),'risk_definition':'one initial action, then unchanged greedy policy for fixed horizon',
        'oracle_only':True})
    policy=OpenVLARuntime();torch=policy.torch;seed_all(20261108)
    paths=sorted(p for p in (ROOT/'runs'/args.source_run).glob(f'task*/checkpoint_{args.step:04d}.pkl')
        if (p.parent/'result.json').exists())[:args.limit]
    if not paths:raise ValueError('No completed source checkpoints')
    for index,path in enumerate(paths):
        meta=pickle.loads(path.read_bytes())['meta']
        if meta['task_id']>=6:raise ValueError('Physical branch discovery limited to train split')
        env,task,states=create_env(meta['task_id']);env.reset();env.set_init_state(states[meta['initial_state_id']])
        obs,_=restore_checkpoint(env,path);image=official_image(obs)
        greedy=policy.predict(image,task.language,layers=[4,16,32]);tokens=greedy['token_ids']
        x=policy.inputs(image,task.language)
        with torch.inference_mode():
            sample=policy.model.generate(**x,max_new_tokens=7,do_sample=True,temperature=1.,
                top_p=1.,top_k=0,prefix_allowed_tokens_fn=lambda b,t:policy.action_ids.tolist())
        sampled=sample[0,-7:].cpu().numpy()
        opposite=tokens.copy();opposite[-1]=policy.action_ids[-1] if greedy['sent_action'][-1]<0 else policy.action_ids[0]
        candidates=[('greedy',tokens),('sample',sampled),('opposite_gripper',opposite)]
        seen=set();unique=[]
        for name,ids in candidates:
            if tuple(ids) not in seen:unique.append((name,ids));seen.add(tuple(ids))
        candidates=unique
        logps=[];risks=[]
        for name,ids in candidates:
            case=out/f'checkpoint{index:02d}_{name}';case.mkdir()
            obs,_=restore_checkpoint(env,path);raw,sent=policy.decode(ids)
            _,full,_,start=policy.score_fixed_prefix(image,task.language,ids,return_raw=True)
            logits=full.logits[0,start:start+7].float()
            logp=float(logits.log_softmax(-1)[torch.arange(7,device=policy.device),torch.as_tensor(ids,device=policy.device)].sum())
            del full;logps.append(logp)
            frames=[];actions=[];success=False;begin=time.time()
            for step in range(args.horizon):
                im=official_image(obs);frames.append(im)
                action=sent if step==0 else policy.predict(im,task.language)['sent_action']
                actions.append(action);obs,reward,done,info=env.step(action.tolist())
                if done:success=True;break
            risks.append(int(not success))
            np.savez_compressed(case/'branch.npz',actions=actions,initial_tokens=ids,
                initial_hidden=greedy['hidden'],initial_raw_action=raw,initial_sent_action=sent)
            import imageio.v2 as imageio
            imageio.mimwrite(case/'rollout.mp4',frames,fps=20,macro_block_size=16)
            result={'source_checkpoint':str(path.relative_to(ROOT)),'candidate':name,'success':success,
                'steps':len(actions),'action_sequence_log_probability':logp,'seconds':time.time()-begin,
                'causal_scope':'single first-action replacement with same physical state and continuation policy'}
            write_json(case/'result.json',result);print('BRANCH',json.dumps(result),flush=True)
        p=np.exp(np.array(logps)-np.max(logps));p=p/p.sum();r=np.array(risks);risk=float(p@r)
        unnorm=p*np.exp(-5*r);q=unnorm/unnorm.sum()
        result={'checkpoint':str(path.relative_to(ROOT)),'candidate_names':[x[0] for x in candidates],
            'candidate_set_conditional_probabilities':p,'observed_branch_failure':r,
            'candidate_set_expected_failure':risk,'frozen_risk_score_gradient':p*(r-risk),
            'oracle_reweighted_probabilities':q,'oracle_expected_failure':float(q@r),
            'warning':'oracle sees branch outcomes; not an online correction or population risk estimate'}
        append_json(out/'summary.jsonl',result);print('BRANCH_SUMMARY',json.dumps(jsonable(result)),flush=True)
        env.close()
    write_json(out/'status.json',{'status':'completed_analysis','checkpoints':len(paths),'experiment_ids':['E07']})

if __name__=='__main__':main()
