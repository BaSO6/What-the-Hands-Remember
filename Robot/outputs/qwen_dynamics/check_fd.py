from common import *
def run(tag):
    pan=data(tag);ww=[]
    for seed in P['seeds']:
        z=np.load(RES/f'path_{tag}_{seed}.npz')
        for i in range(32):
            d=Design(pan,i,0)
            for pos in (0,3,4):
                lam=z['nodes'][pos,1]
                tangent=z['path'][i,pos,1]
                e=1e-8
                arms=[]
                for h in [e,-e]:
                    p=d.p0+(lam+h)*d.dp
                    assert float(p.min())>0
                    arms.append(pan.measure(stock(d,seed,p)[16])[0].numpy())
                fd=(arms[0]-arms[1])/(2*e)
                ww.append(frame(tag,seed,i,dose=lam,ad=tangent,fd=fd,abs_err=abs(fd-tangent)))
    u=pd.concat(ww)
    u.to_csv(RES/f'fd_{tag}.csv',index=False)
    print(tag,u.groupby('dose').abs_err.agg(['mean','max']))
if __name__=='__main__':run(sys.argv[1])
