"""Refit for new, never-seen DEV initializations. No evaluation labels in deploy.npz."""
import hashlib,time
from gru import *
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def make_net(weights,prefix):
    net=Net()
    net.load_state_dict({k:torch.from_numpy(weights[prefix+k]) for k in net.state_dict()})
    return net.eval()
def make(out):
    out.mkdir(exist_ok=False);start=time.perf_counter()
    torch.use_deterministic_algorithms(True)
    a,y,_=data();ids=np.arange(len(y));ww={};t=a['task'];w=weights(t)
    states=np.concatenate((a['proprio'],a['action']),2)
    ww['clock']=np.array([np.mean(a['clock']),np.std(a['clock'])])
    for L in [1,8]:
        seq,c=tensors(a,ids,L);s=states[:,-L:]
        m=np.einsum('i,ijk->k',w,s)/L
        sd=np.sqrt(np.einsum('i,ijk->k',w,(s-m)**2)/L)
        ww[f'm{L}']=m;ww[f'sd{L}']=sd
        for seed in [1729,2718,3141]:
            torch.manual_seed(seed);net=Net()
            opt=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.01,foreach=False)
            w0=w*(1+y[:,0]);wt=torch.tensor(w0/w0.sum(),dtype=torch.float32)
            target=torch.tensor(y,dtype=torch.float32)
            for _ in range(60):
                bce=nn.functional.binary_cross_entropy_with_logits(net(seq,c),target,reduction='none')
                loss=(wt*bce.mean(1)).sum();opt.zero_grad();loss.backward();opt.step()
            for k,v in net.state_dict().items():ww[f'L{L}s{seed}_'+k]=v.detach().numpy()
    # Freeze train-only linear transformations and four heads for Current and History.
    for f in ('Current','History'):
        x=features(a,ids,f);m,_=train(x,y,t)
        for k,v in m.items():ww[f+'_'+k]=v
        vec=[states[:,-1]]
        if f=='History':vec.append((states[:,:-1]-states[:,[-1]]).reshape(len(ids),-1))
        raw=np.column_stack(vec);mu=np.mean(raw,axis=0);sd=np.std(raw,axis=0)
        z=(raw-mu)/np.where(sd>1.e-7,sd,1)*(sd>1.e-7)
        # Use the same PCA axes out of sample, even where raw rank exceeds n.
        blocks=[];scale=[]
        for i,b in enumerate([z[:,:16],z[:,16:]][:len(vec)]):
            v=max(1,np.mean((b*b).sum(1)))**.5
            blocks.append(b/v);scale.extend([v]*b.shape[1])
        b=np.column_stack(blocks)
        basis=np.linalg.lstsq(b,x[:,11:],rcond=1e-10)[0]
        assert np.max(abs(b@basis-x[:,11:]))<1e-7
        ww[f+'_mu']=mu;ww[f+'_proj']=basis/np.array(scale)[:,None]/np.where(sd>1.e-7,sd,1)[:,None]*(sd>1.e-7)[:,None]
    np.savez_compressed(out/'deploy.npz',**ww)
    dev=[]
    for i in range(120):
        name='cp_kvm_dev31_e2fresh_20261212_%03d_t%02d'%(i,i%10)
        dev.append(dict(world=name,task=i%10,seed=int(hashlib.sha256(name.encode()).hexdigest()[:8],16),block=i//20+1))
    assert len(set(r['seed'] for r in dev))==120 and not set(r['seed'] for r in dev)&set(a['seed'])
    csvout(out/'fresh_manifest.csv',dev)
    write(out/'plan.json',dict(status='PREPARED_NOT_EXECUTED',backbone='OpenVLA 80970322773f81baa2e22fe495d0487b93a05cfa',primary='GRU8s1729_W_z',matched=['GRU1s1729_W_z','Current_S_z','NOOP','Z_NEG','History_J_full','GRU8s1729_W_full'],secondary='all three seeds, equal-score average, all six directions retained',initial='blocks 1-2 (40), no refit during validation',criterion='R>=3, H<=1, R-H>=2. Report full and excluding task 02 regardless.',extension='blocks 3-4 for total DEV 120; blocks 5-6 optional for DEV 160; same tasks, new initializations, do not merge with held-out task cross-validation',tie='zero margin, NOOP then menu; round margin to 12 decimals',seconds=time.perf_counter()-start,model_sha256=sha(out/'deploy.npz'),manifest_sha256=sha(out/'fresh_manifest.csv')))
if __name__=='__main__':make(Path(sys.argv[1]))
