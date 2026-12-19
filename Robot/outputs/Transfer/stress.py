"""Robustness to changes in which calibration trajectory is relevant."""
from robust import *
def encode_stress(x,methods):
    x=x.contiguous().view(64,-1,128)
    center,info=prepare_center(x)
    s,diff,att=components(x,info)
    n=x.shape[1];err=info[1]
    def protect(z):
        costs=z.reshape(32,4,6,n,-1).sum(2)
        # Half nominal distribution plus half shifted to the highest loss state.
        return .5*costs.sum(1)+2.*costs.amax(1)
    for name in methods:
        w=(directory/(name+'.bin')).read_bytes()
        prior=torch.tensor(np.frombuffer(w,dtype='f').reshape(24,32).T.copy()).double()[:,:,None]
        kt=protect(prior[:,:,:,None]*diff)
        vt=protect((att*prior).unsqueeze(-1))*torch.from_numpy(err.reshape(64,n,-1)[32:])
        loss=torch.cat([kt,vt]).numpy().reshape(err.shape)
        loss[:32*n,0]=loss[:,1:].max()*10+1.
        prefix=s+w+raw(center)
        packet,used=pack(x,name,info,loss,len(prefix),center)
        yield name,prefix+packet,len(prefix)+used
if __name__=='__main__':
    import run,sys
    run.run(sys.argv[1],'stress',sys.argv[2:],encode_stress,restore)
