"""E00/E05 rollout acquisition; checkpoints/features reused by E01-E11."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

from runtime import (ROOT,OpenVLARuntime,append_json,create_env,official_image,
    physical_observation,save_checkpoint,seed_all,source_hashes,write_json)
import numpy as np


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tasks',default='0,1');ap.add_argument('--initial-states',default='0,1,2')
    ap.add_argument('--run',required=True);ap.add_argument('--max-steps',type=int,default=220)
    ap.add_argument('--feature-stride',type=int,default=5);ap.add_argument('--checkpoint-stride',type=int,default=20)
    ap.add_argument('--seed',type=int,default=20261108);ap.add_argument('--allow-confirmation',action='store_true')
    ap.add_argument('--intervention',choices=['none','remove','random','sham'],default='none')
    ap.add_argument('--direction');ap.add_argument('--strength',type=float,default=.5)
    ap.add_argument('--adapter');ap.add_argument('--adapter-name',default='default')
    args=ap.parse_args();config=json.loads((ROOT/'campaign.json').read_text())
    tasks=[int(v) for v in args.tasks.split(',')];states=[int(v) for v in args.initial_states.split(',')]
    if set(tasks)&set(config['confirmation_tasks']) and not args.allow_confirmation:
        raise ValueError('Confirmation set is locked until intervention choices are frozen.')
    run=ROOT/'runs'/args.run;run.mkdir(parents=True,exist_ok=True)
    config_record={'arguments':vars(args),'campaign':config,'code_sha256':source_hashes(),
                   'experiment_ids':['E00','E05'],'source':'new robot simulation with official pretrained policy'}
    if args.intervention!='none':config_record['experiment_ids'].append('E06')
    if args.adapter:config_record['experiment_ids'].append('E08')
    old=run/'run.json'
    if old.exists():
        previous=json.loads(old.read_text())
        if previous['arguments']!=vars(args) or previous['code_sha256']!=config_record['code_sha256']:
            raise ValueError('Refusing to change configuration or code of an existing run.')
    else:write_json(old,config_record)
    seed_all(args.seed)
    print('Loading official pretrained model',flush=True)
    policy=OpenVLARuntime();print('Model ready',flush=True)
    if args.adapter:
        from peft import PeftModel
        policy.model.language_model=PeftModel.from_pretrained(policy.model.language_model,args.adapter,
            adapter_name=args.adapter_name,is_trainable=False).eval()
    intervention=None
    if args.intervention!='none':
        if not args.direction:raise ValueError('Intervention requires a training-only direction file')
        from interventions import ActivationIntervention
        intervention=ActivationIntervention(policy,args.direction,args.intervention,args.strength)
    for task_id in tasks:
        env,task,initial_states=create_env(task_id)
        print('TASK',task_id,task.language,flush=True)
        for init_id in states:
            ep=run/f'task{task_id:02d}_init{init_id:03d}';ep.mkdir(exist_ok=True)
            if (ep/'result.json').exists():continue
            episode_start=time.time();seed_all(args.seed+1000*task_id+init_id)
            env.reset();obs=env.set_init_state(initial_states[init_id])
            for _ in range(config['settle_steps']):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
            meta={'task_id':task_id,'initial_state_id':init_id,'instruction':task.language,
                  'seed':args.seed+1000*task_id+init_id,'split':'train' if task_id in config['train_tasks'] else ('confirmation' if task_id in config['confirmation_tasks'] else 'development')}
            write_json(ep/'episode.json',meta)
            records=[];features=[];feature_steps=[];frames=[];success=False;error=None
            try:
                for step in range(args.max_steps):
                    image=official_image(obs);physical=physical_observation(env,obs)
                    if step%args.checkpoint_stride==0:
                        save_checkpoint(env,ep/f'checkpoint_{step:04d}.pkl',{**meta,'step':step})
                        np.savez_compressed(ep/f'observation_{step:04d}.npz',image=image,
                            raw_image=obs['agentview_image'],**{k:v for k,v in physical.items() if k!='object_names'})
                    layers=config['hidden_layers'] if step%args.feature_stride==0 else ()
                    if intervention:intervention.records=[]
                    pred=policy.predict(image,task.language,layers=layers)
                    if intervention:pred['intervention_magnitudes']=np.array(intervention.records)
                    if layers:features.append(pred.pop('hidden'));feature_steps.append(step)
                    obs_next,reward,done,info=env.step(pred['sent_action'].tolist())
                    after=physical_observation(env,obs_next)
                    record={**pred,'step':step,'proprio':physical['proprio'],
                        'object_positions':physical['object_positions'],'contact_count':physical['contact_count'],
                        'actuator_ctrl_after':after['actuator_ctrl'],'qpos_after':after['qpos'],
                        'qvel_after':after['qvel'],'proprio_after':after['proprio'],
                        'object_positions_after':after['object_positions'],'success':bool(done)}
                    records.append(record);frames.append(image);obs=obs_next
                    if step%20==0:
                        print(json.dumps({'episode':ep.name,'step':step,'seconds':round(time.time()-episode_start,1),
                            'action':pred['sent_action'].round(3).tolist(),'success':bool(done)}),flush=True)
                        write_json(run/'status.json',{'status':'running','episode':ep.name,'step':step,'updated_at_unix':time.time()})
                    if done:success=True;break
            except Exception:
                error=traceback.format_exc();print(error,flush=True)
            if records:
                arrays={k:np.asarray([r[k] for r in records]) for k in records[0]}
                np.savez_compressed(ep/'trajectory.npz',**arrays,features=np.asarray(features),feature_steps=np.asarray(feature_steps),
                                    hidden_layers=np.asarray(config['hidden_layers']),object_names=np.asarray(physical['object_names']))
                try:
                    import imageio.v2 as imageio
                    imageio.mimwrite(ep/'rollout.mp4',frames,fps=20,macro_block_size=16)
                except Exception as e:print('Video error',repr(e),flush=True)
            result={**meta,'success':success,'steps':len(records),'seconds':time.time()-episode_start,
                    'error':error,'valid_episode':error is None,'status':'completed' if error is None else 'failed'}
            write_json(ep/'result.json',result);append_json(run/'episodes.jsonl',result)
            print('EPISODE_RESULT',json.dumps(result),flush=True)
        env.close()
    write_json(run/'status.json',{'status':'completed_acquisition','updated_at_unix':time.time()})


if __name__=='__main__':main()
