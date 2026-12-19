"""Exploratory activation intervention with matched random/sham controls."""
import argparse,json
import numpy as np
from runtime import ROOT,write_json,source_hashes

def fit(args):
    examples=[]
    for run in args.sources.split(','):
        for rp in sorted((ROOT/'runs'/run).glob('task*/result.json')):
            r=json.loads(rp.read_text())
            if r['task_id']>=6 or not r['valid_episode']:continue
            d=np.load(rp.parent/'trajectory.npz');matches=np.where(d['feature_steps']==20)[0]
            if not len(matches):continue
            h=d['features'][matches[0],list(d['hidden_layers']).index(32)].astype(float)
            examples.append((h,int(not r['success']),str(rp.relative_to(ROOT))))
    x=np.array([e[0] for e in examples]);y=np.array([e[1] for e in examples])
    if len(set(y))<2:raise ValueError('Need success and failure examples; do not fabricate labels.')
    good=x[y==0].mean(0);bad=x[y==1].mean(0);direction=bad-good
    direction/=np.linalg.norm(direction)
    random=np.random.default_rng(20261108).normal(size=direction.shape)
    random-=direction*np.dot(random,direction);random/=np.linalg.norm(random)
    path=ROOT/'runs'/args.run;path.mkdir(parents=True,exist_ok=True)
    if (path/'direction.npz').exists():raise ValueError('Existing direction is immutable')
    np.savez(path/'direction.npz',center=good,direction=direction,random_direction=random)
    write_json(path/'fit.json',{'experiment_ids':['E03','E06'],'n':len(y),'failures':int(y.sum()),
        'examples':[e[2] for e in examples],'feature_time':20,'layer':32,'code_sha256':source_hashes(),
        'interpretation':'exploratory mean-difference direction; not established harmful signal',
        'limitations':['small imbalanced sample','task confounding','no independent risk calibration']})

class ActivationIntervention:
    def __init__(self,policy,path,mode,strength=.5):
        torch=policy.torch;data=np.load(path);self.records=[]
        center=torch.tensor(data['center'],device=policy.device,dtype=torch.float32)
        direction=torch.tensor(data['direction'],device=policy.device,dtype=torch.float32)
        change=torch.tensor(data['random_direction'] if mode=='random' else data['direction'],device=policy.device,dtype=torch.float32)
        def hook(module,args,output):
            h=output[:,-1,:].float()
            amount=((h-center)*direction).sum(-1).clamp_min(0)*strength
            if mode=='sham':amount=amount*0
            self.records.append(float(amount[0].detach()))
            result=output.clone();result[:,-1,:]=(h-amount[:,None]*change).to(output.dtype)
            return result
        self.handle=policy.model.language_model.model.norm.register_forward_hook(hook)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--sources',required=True);ap.add_argument('--run',required=True)
    fit(ap.parse_args())
