"""Render official human demonstrations in the evaluation camera pipeline."""
import h5py,json
from runtime import *

def main():
    out=ROOT/'datasets/expert_transfer_v1';out.mkdir(parents=True,exist_ok=True)
    config=json.loads((ROOT/'models/openvla-spatial/config.json').read_text())
    stats=config['norm_stats']['libero_spatial']['action']
    lo=np.array(stats['q01']);hi=np.array(stats['q99']);mask=np.array(stats['mask'])
    bins=np.linspace(-1,1,config['n_action_bins']);vocab=config['text_config']['vocab_size']-config['pad_to_multiple_of']
    rows=[]
    for task_id in [0,1]:
        env,task,states=create_env(task_id);env.reset()
        file=ROOT/'datasets/LIBERO/libero_spatial'/f'{task.name}_demo.hdf5'
        with h5py.File(file,'r') as data:
            for demo_id in [0,1,2]:
                demo=data['data'][f'demo_{demo_id}'];n=len(demo['actions'])
                for step in np.linspace(10,n-10,6,dtype=int):
                    obs=env.set_init_state(demo['states'][step]);image=official_image(obs)
                    sent=demo['actions'][step].astype(float);raw=sent.copy();raw[-1]=(1-sent[-1])/2
                    normalized=np.where(mask,2*(raw-lo)/(hi-lo+1e-12)-1,raw);normalized=np.clip(normalized,-1,1)
                    tokens=vocab-np.digitize(normalized,bins)
                    name=f'task{task_id}_demo{demo_id}_step{step}.npz'
                    np.savez_compressed(out/name,image=image,tokens=tokens,sent_action=sent,normalized_action=normalized)
                    rows.append({'file':name,'instruction':task.language,'split':'transfer_holdout' if demo_id==2 else 'transfer_train',
                        'source_dataset':str(file.relative_to(ROOT)),'demo':demo_id,'step':int(step),'task_id':task_id,
                        'image_provenance':'stored simulator state rendered at 256 then official 224 preprocessing'})
        env.close()
    write_json(out/'manifest.json',{'rows':rows,'source':'official LIBERO human simulator demonstrations',
        'not_real_robot_hardware':True,'code_sha256':source_hashes()})
    print('EXPERT_SAMPLES',len(rows),flush=True)

if __name__=='__main__':main()
