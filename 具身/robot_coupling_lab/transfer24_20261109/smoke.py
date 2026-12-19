from core import *
seed_all(CONF['seed']);OUT.mkdir(exist_ok=True)
p=Policy();t=CONF['tasks'][0];env,obs=task_env(t,20);im=official_image(obs)
start=time.time();official=p.predict(im,t['instruction'],layers=LAYERS)
b=p.batch_predict([im,im],[t['instruction'],instruction(CONF['tasks'][16],'single')],features=True)
solo=p.batch_predict([im],[t['instruction']],features=True)[0]
report={'official_vs_batched_tokens_equal':bool(np.array_equal(official['token_ids'],b[0]['token_ids'])),
 'single_vs_batch_tokens_equal':bool(np.array_equal(solo['token_ids'],b[0]['token_ids'])),
 'official_vs_batched_logit_max_error':float(np.max(abs(official['valid_logits']-b[0]['valid_logits']))),
 'single_vs_batch_logit_max_error':float(np.max(abs(solo['valid_logits']-b[0]['valid_logits']))),
 'catalog_tokens':p.inputs(im,instruction(t,'catalog'))['input_ids'].shape[1],
 'model_parameters':sum(x.numel() for x in p.model.parameters()),'head_parameters':sum(x.numel() for x in p.residual.parameters()),'seconds':time.time()-start}
assert report['official_vs_batched_tokens_equal'],report
assert report['single_vs_batch_tokens_equal'],report
p.reset('llm');report['llm_trainable']=sum(x.numel() for x in p.params())
v,h,ids=p.fixed(im,t['instruction'],solo['token_ids'],True);loss=torch.nn.functional.cross_entropy(v,ids);loss.backward()
report['llm_gradient_norm']=float(sum(x.grad.square().sum() for x in p.params() if x.grad is not None).sqrt())
p.reset('head');v,h,ids=p.fixed(im,t['instruction'],solo['token_ids'],True);loss=torch.nn.functional.cross_entropy(v,ids);loss.backward()
report['head_gradient_norm']=float(sum(x.grad.square().sum() for x in p.params() if x.grad is not None).sqrt())
p.reset();env.close()
for suite_index in [8,16]:
 env,obs=task_env(CONF['tasks'][suite_index],20);env.close()
report['other_suites_load']=True
write_json(OUT/'smoke.json',report);print(json.dumps(report),flush=True)
