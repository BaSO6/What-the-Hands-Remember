"""v3: correct out-of-vocabulary task handling without retraining existing GRU models.
Also run capacity-matched time and ID controls with zeroed sensory inputs."""
from gru import *
from freeze import make_net
def run(out):
    out.mkdir(exist_ok=False);start=time.perf_counter();a,y,_=data();p={}
    torch.use_deterministic_algorithms(True)
    orig=dict(np.load(ROOT/'gru/oof.npz'));saved=dict(np.load(ROOT/'gru/models.npz'))
    rec=[];control_models={}
    for sc,sp,u,tr,te in splits(a):
        w=weights(a['task'][tr])*(1+y[tr,0]);w=torch.tensor(w/w.sum(),dtype=torch.float32)
        target=torch.tensor(y[tr],dtype=torch.float32)
        for L in [1,8]:
            seq,tc=tensors(a,tr,L)
            unknown=np.setdiff1d(np.arange(10),np.unique(a['task'][tr]))
            assert (sp=='world') or np.array_equal(unknown[np.isin(unknown,a['task'][te])],np.unique(a['task'][te]))
            assert (tc[tr][:,unknown]==0).all()
            tc[:,unknown]=0
            for seed in [1729,2718,3141]:
                name=f'{sc}|{sp}|GRU{L}s{seed}|W'
                net=make_net(saved,name+'|'+u+'|')
                with torch.no_grad():v=torch.sigmoid(net(seq[te],tc[te])).numpy()
                if sp=='world':assert np.array_equal(orig[name][te],v)
                if name not in p:p[name]=np.full((40,7),np.nan)
                p[name][te]=v
                if L!=8:continue
                for key in ['OnlyID','IDClock']:
                    z=torch.zeros_like(seq);c=tc.clone()
                    if key=='OnlyID':c[:,-1]=0
                    k=f'{sc}|{sp}|GRU{key}s{seed}|W';torch.manual_seed(seed);net=Net()
                    opt=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.01,foreach=False)
                    for epoch in range(60):
                        bce=nn.functional.binary_cross_entropy_with_logits(net(z[tr],c[tr]),target,reduction='none')
                        loss=(w*bce.mean(1)).sum()
                        opt.zero_grad();loss.backward();opt.step()
                    net.eval()
                    with torch.no_grad():res=torch.sigmoid(net(z[te],c[te])).numpy()
                    if k not in p:p[k]=np.full((40,7),np.nan)
                    p[k][te]=res
                    for nm,t in net.state_dict().items():control_models[k+'|'+u+'|'+nm]=t.numpy()
    np.savez_compressed(out/'oof.npz',**p);np.savez_compressed(out/'controls.npz',**control_models)
    write(out/'run.json',dict(seconds=time.perf_counter()-start,control_fits=len(control_models)//6))
if __name__=='__main__':run(Path(sys.argv[1]))
