"""Integration checks, not evidence of research improvement."""
from runtime import *

def main():
    seed_all(20261108)
    out=ROOT/'runs/integration_v1';out.mkdir(parents=True,exist_ok=True)
    env,task,states=create_env(0)
    env.reset();obs=env.set_init_state(states[0])
    for _ in range(10):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
    image=official_image(obs)
    print('SIMULATOR_READY',task.language,image.shape,flush=True)
    save_checkpoint(env,out/'state.pkl',{'task_id':0})
    actions=[[.1,0,0,0,0,0,-1],[0,.1,0,0,0,0,-1],[0,0,.1,0,0,0,-1]]
    first=[]
    for a in actions:
        o,_,_,_=env.step(a);first.append(env.get_sim_state().copy())
    restored,_=restore_checkpoint(env,out/'state.pkl')
    replay_image=official_image(restored)
    errors=[]
    for a,s in zip(actions,first):
        env.step(a);errors.append(float(np.max(np.abs(s-env.get_sim_state()))))
    report={'image_replay_max_error':int(np.max(np.abs(image.astype(int)-replay_image.astype(int)))),
            'state_replay_max_errors':errors,'model_checks':'pending'}
    write_json(out/'checks.json',report)
    assert max(errors)<1e-8,report
    assert report['image_replay_max_error']==0,report
    print('REPLAY_PASSED',report,flush=True)
    policy=OpenVLARuntime()
    pred=policy.predict(image,task.language,layers=[0,4,8,16,24,32])
    with policy.torch.inference_mode():
        official=policy.model.predict_action(**policy.inputs(image,task.language),unnorm_key='libero_spatial',do_sample=False)
    delta=float(np.max(np.abs(official-pred['raw_action'])))
    fixed=policy.score_fixed_prefix(image,task.language,pred['token_ids'])
    report.update({'model_checks':'passed' if delta<1e-8 else 'failed','decoder_max_error':delta,
        'fixed_prefix_max_logit_error':float(np.max(np.abs(fixed['valid_logits']-pred['valid_logits']))),
        'tokens':pred['token_ids'],'action':pred['sent_action'],'valid_mass':pred['valid_probability_mass']})
    write_json(out/'checks.json',report)
    print('MODEL_CHECKS',jsonable(report),flush=True)
    assert delta<1e-8
    env.close()

if __name__=='__main__':main()
