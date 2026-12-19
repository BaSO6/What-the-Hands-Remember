"""Rebuild compact costs from the original DATA8014 experiments (local workspace only)."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent.parent.parent/'具身/dynamic_failure_experiment'
FILES=json.loads((SOURCE/'MANIFEST.json').read_text())['files']
def checked(name):
    p=SOURCE/name
    assert hashlib.sha256(p.read_bytes()).hexdigest()==FILES[name]
    return p

checked('experiment.py')
sys.path.insert(0,str(SOURCE))
import experiment as ex
assert Path(ex.__file__).resolve()==SOURCE/'experiment.py'
cfg=json.loads(checked('config.json').read_text())
assert cfg['length']==120 and cfg['quiet_steps']==8
assert cfg['action_steps']==[0,3,2,8] and cfg['step_cost']==.05
data={'steps':np.array(cfg['action_steps']),'truth':ex.TRUE_FAILURE,'seeds':np.array(cfg['seeds'])}

def encode_visible(x,params):
    # Neither object identity requested later nor future states are given to this function.
    xx=x[:,:112,:]
    inp=dict(sensor=xx[:,:,:3],visible=xx[:,:,3]>0,paused=xx[:,:,4]>0,
             action=xx[:,:,5:8].argmax(2),entity=xx[:,:,8:10].argmax(2))
    return ex.filter_predict(params,inp)[:,-1]

for idx,seed in enumerate(cfg['seeds']):
    K=str(seed)
    name='results/'+K+'/'
    with np.load(checked(name+'filter_parameters.npz'),allow_pickle=False) as z:
        model=dict(z)
    dev=ex.generate(seed*20+1,800,cfg)
    test=ex.generate(seed*20+3,2000,cfg,True)
    with np.load(SOURCE/name/'checkpoint_inputs.npz',allow_pickle=False) as z:
        for key in ['x','sensor','visible','paused','entity','action','query']:
            np.testing.assert_array_equal(test[key],z['random_occluded_'+key])
        np.testing.assert_array_equal(ex.terminal_state(test),z['random_occluded_states'])
    # Original experiments stored only one sampled target per episode.
    assert not test['visible'][:,112:].any() and test['paused'][:,112:].all()
    np.testing.assert_array_equal(test['states'][:,111],test['states'][:,-1])
    data[K+'_dev']=encode_visible(dev['x'],model)
    data[K+'_test']=encode_visible(test['x'],model)
    data[K+'_est']=model['action_failure']
    data[K+'_states']=test['states'][:,-1,:].astype(np.int8)
    data[K+'_query']=test['query'].astype(np.int8)
    with np.load(checked(name+'checkpoint_predictions.npz'),allow_pickle=False) as z:
        np.testing.assert_array_equal(data[K+'_test'][np.arange(2000),test['query']],
                                      z['random_occluded__filter'])
    print(seed,'replayed visible inputs and queried posterior match. Both objects reconstructed.')
np.savez_compressed(OUT/'toy.npz',**data)
R=OUT.parent/'Recovery_Decisions'
e1=json.loads((R/'selector_panel.json').read_text())['E1']
Y={r['id']:r['y'] for r in e1['rows']}
with (R/'e1_pairs.csv').open() as f:
    pairs=[[r['left'],r['right']] for r in csv.DictReader(f) if r['selected']=='1']
assert len(pairs)==20 and sorted(sum(pairs,[]))==sorted(Y)
(OUT/'long.json').write_text(json.dumps(dict(menu=e1['menu'],y=Y,pairs=pairs),indent=2)+'\n')
