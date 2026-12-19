"""Paired layer and gradient checks of the proxy after all KL results are fixed."""
from stats import *
out=Path('../../outputs/ACL_KV_20261215/formal/keys')
def save(name,rows):
    f=out/(name+'.csv')
    with f.open('w')as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    diag=[];layers=[];groups=[]
    for mode in ('official','middle'):
        vals={(r['uid'],r['method']):r for r in csv.DictReader(open(out/(mode+'_states.csv')))}
        data=[];grads=[]
        for u in probes:
            a=load(P/'key_cache'/mode/(u+'.npz'))
            folder='forensics' if mode=='official' else 'mid_cache'
            with np.load(P/folder/'panel'/(u+'.npz'))as f:gn=f['grad' if mode=='official' else 'gn'].astype(float)
            data.append(a['stats']);grads.append(gn)
        stats=np.stack(data).astype(float)
        g=np.stack(grads).astype(float)**2
        assert np.isfinite(g).all() and (g.sum((1,2))>0).all()
        total=g.sum((1,2));k=g[:,:,0]
        for bit in (3,4):
            var=stats[:,bit-3]
            val=var[:,:,:,1]+var[:,:,:,2]
            proxy=1-val[:,1].sum(1)/val[:,0].sum(1)
            for l in range(32):
                a=var[:,:,l].sum(0)
                layers.append(dict(cohort=mode,bit=bit,layer=l+1,k_fraction=np.mean(k[:,l]/total),v_fraction=np.mean(g[:,l,1]/total),proxy_reduction=1-a[1,1:3].sum()/a[0,1:3].sum(),mse_increase=a[1,0]/a[0,0]-1,projection_reduction=1-a[1,2]/a[0,2],change_fraction=a[1,-1]/(2000*32*128*256)))
            def vector(name,metric):return np.array([float(vals[uid,name+str(bit)][metric])for uid in probes])
            dc=vector('Correct','kl')-vector('Refined','kl');dF=vector('Correct','kl_F')-vector('Refined','kl_F')
            phy=vector('Correct','error')-vector('Refined','error')
            nchange=var[:,1,:,3].sum(1)/(32*32*128*256)
            for j,uid in enumerate(probes):
                diag.append(dict(uid=uid,cohort=mode,bit=bit,gradient_k=k[j].sum()/total[j],gradient_late=k[j,24:].sum()/total[j],proxy_reduction=proxy[j],changed=nchange[j],kl_delta=dc[j],kl_F_delta=dF[j],response_delta=phy[j]))
            for name,mask in [('all',np.ones(2000,dtype=bool))]+[(s,np.arange(2000)//500==i)for i,s in enumerate(suites)]:
                v=var[mask].sum((0,2))
                def corr(y,x):return np.corrcoef(y[mask],x[mask])[0,1]
                groups.append(dict(cohort=mode,bit=bit,group=name,n=mask.sum(),all_improved_proxy=(proxy[mask]>0).sum(),changed=nchange[mask].mean(),proxy_reduction=proxy[mask].mean(),mse_change=v[1,0]/v[0,0]-1,proj_reduction=1-v[1,2]/v[0,2],gradient_k=np.mean((k.sum(1)/total)[mask]),native_kl_reduction=dc[mask].mean(),native_kl_wins=(dc[mask]>0).sum(),f_n_disagree=(dc[mask]*dF[mask]<0).sum(),kl_response_disagree=(dc[mask]*phy[mask]<0).sum(),corr_delta_proxy=corr(dc,proxy),corr_delta_grad=corr(dc,k.sum(1)/total),corr_delta_F=corr(dc,dF),corr_delta_response=corr(dc,phy)))
    save('diagnosis',groups);save('layers',layers);save('delta',diag)
if __name__=='__main__':run()
