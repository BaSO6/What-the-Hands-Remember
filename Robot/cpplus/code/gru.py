from core import *
import torch
from torch import nn
torch.set_num_threads(1)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.rec=nn.GRU(16,8,batch_first=True)
        self.head=nn.Linear(19,7)
    def forward(self,x,c):
        return self.head(torch.cat((self.rec(x)[1][0],c),dim=1))
def tensors(a,tr,length):
    s=np.concatenate([a['proprio'],a['action']],2)[:,-length:,:];t=a['task']
    w=weights(t[tr]);b=s[tr];m=np.einsum('i,ijk->k',w,b)/length
    sd=np.sqrt(np.einsum('i,ijk->k',w,(b-m)**2)/length)
    clk=a['clock'];cm=np.sum(clk[tr]*w);cs=np.sqrt(np.sum(w*(clk[tr]-cm)**2))
    return [torch.tensor(z,dtype=torch.float32) for z in (np.where(sd>1e-6,(s-m)/np.maximum(sd,1e-6),0),np.c_[np.eye(10)[t],(clk-cm)/cs])]
def run(out):
    out.mkdir(exist_ok=False);start=time.perf_counter();a,y,_=data()
    torch.use_deterministic_algorithms(True)
    p={};models={};records=[]
    for sc,sp,u,tr,te in splits(a):
        ytr=y[tr];target=torch.tensor(ytr,dtype=torch.float32)
        w=weights(a['task'][tr])*(1+ytr[:,0]);w=torch.tensor(w/w.sum(),dtype=torch.float32)
        for length in [1,8]:
            seq,tc=tensors(a,tr,length);xx=seq[tr];cc=tc[tr]
            for seed in [1729,2718,3141]:
                torch.manual_seed(seed);net=Net()
                opt=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.01,foreach=False)
                t0=time.perf_counter()
                for n in range(60):
                    bce=nn.functional.binary_cross_entropy_with_logits(net(xx,cc),target,reduction='none')
                    loss=(w*bce.mean(1)).sum()
                    opt.zero_grad();loss.backward();opt.step()
                t1=time.perf_counter();net.eval()
                with torch.no_grad():v=torch.sigmoid(net(seq[te],tc[te])).numpy()
                t2=time.perf_counter();assert np.isfinite(v).all()
                key=f'{sc}|{sp}|GRU{length}s{seed}|W'
                if key not in p:p[key]=np.full((40,7),np.nan)
                p[key][te]=v
                for k,z in net.state_dict().items():models[f'{key}|{u}|{k}']=z.numpy()
                records.append(dict(key=key,fold=u,nparam=sum(o.numel() for o in net.parameters()),fit_s=t1-t0,score_s=t2-t1,n_test=len(te),final_epoch_pre_step_loss=loss.item()))
        if len(records)%60==0:print(len(records),time.perf_counter()-start,flush=True)
    np.savez_compressed(out/'oof.npz',**p);np.savez_compressed(out/'models.npz',**models);csvout(out/'cost.csv',records)
    write(out/'run.json',dict(torch=torch.__version__,seconds=time.perf_counter()-start,models=len(records),epochs=60))
if __name__=='__main__':run(Path(sys.argv[1]))
