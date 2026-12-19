"""Exercise the new branch dispatcher using old, real logs, no new physics.
The log player checks every command, streaming only the current observation to the model."""
from closed_loop import *
import tempfile,importlib.util,types
def test(raw):
    plan(raw)
    spec=importlib.util.spec_from_file_location('logged_e0',raw/'e0.py')
    e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
    models=Selector(ROOT/'frozen');seen=set();ncmd=0;npaths=0;methods=0
    with tempfile.TemporaryDirectory() as td:
        for w,folder,seq,fr in entries(raw):
            lang=read(folder/'world.json')['language']
            def init(*args):return None,np.load(folder/'initial_state.npy')
            def make(task,seed):return types.SimpleNamespace(close=lambda:None),types.SimpleNamespace(language=lang),None
            class Recorded:
                def predict(self,pixels,language):
                    return {'action':np.array(self.row['action'] if self.row['tick']!=seq[-1]['tick'] else seq[-1]['action'])}
            def play(policy,watcher,task,obs,save,path,history):
                nonlocal ncmd,npaths
                npaths+=1
                trajectory=[]
                with (folder/(path+'.jsonl')).open() as f:
                    for line in f:
                        v=json.loads(line);trajectory.append(v);policy.row=v
                        x=v['proprio'];watcher.obs={'robot0_eef_pos':x[:3],'robot0_eef_quat':x[3:7],'robot0_gripper_qpos':x[7:]}
                        pred=policy.predict(fr[-1] if v['tick']==seq[-1]['tick'] else None,lang)
                        assert np.array_equal(v['action'],pred['action'])
                        ncmd+=1
                return trajectory,None
            e.initialize=init;e.make_env=make;e.rollout=play
            z=one_world(e,Recorded(),models,w,Path(td)/w['world'],seen,False)
            methods+=len(z)
            truth=read(folder/'RESULTS.json')
            outcomes={b['candidate']:b['success'] for b in truth['branches']}
            assert all(r['Y']==outcomes[r['choice']] and r['Y0']==truth['y0'] for r in z)
    assert len(seen)==40
    print(json.dumps(dict(status='DISPATCH_ONLY_OLD_LOGS',old_worlds=len(seen),matched_commands=ncmd,paths=npaths,decision_rows_checked=methods,new_physics=0,new_openvla_calls=0)))
if __name__=='__main__':test(Path(sys.argv[1]).resolve())
