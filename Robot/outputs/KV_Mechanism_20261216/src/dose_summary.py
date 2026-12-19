from summarize import *
p=[read('results/pairs/'+r['name']+'.json') for r in rows]
d=[read('results/dose/'+r['name']+'.json') for r in rows]
assert all(v['sha']==u['sha']==r['sha256'] for v,u,r in zip(p,d,rows))
data=[v['settings'] for v in d]
tv=np.array([[s['root_tv'] for s in y] for y in data])
def arr(key):return np.array([[[t[key] for t in s['results']] for s in y] for y in data])
n=arr('norm')
norm_error=abs(n[...,1,:]-n[...,0,:].min(-1,keepdims=True))
assert np.allclose(n[...,1,:],n[...,0,:].min(-1,keepdims=True),rtol=2.e-5,atol=1.e-5)
old=np.array([[t['all']['kl'] for t in v['transplant']] for v in p])
base=arr('donor')[:,0]
check=np.abs(base[:,:,[0,1,2,3,4,8]]-old[:,:,[0,2,3,4,5,8]])
out={'max_control_abs_diff':check.max(),'max_norm_error':norm_error.max(),'mean_scaled_norm':n[...,1,:].mean(),'state_tv_goal':stats(tv[:,0]),'state_tv_other':stats(tv[:,1]),'state_tv_gap':stats(tv[:,0]-tv[:,1])}
assert check.max()<.005
x=base.mean(1)
for j,r in enumerate(['target','bg','random']):
 out[r]=gain(x[:,0],x[:,5+j])
 if j:out['vs_'+r]=stats(x[:,5+j]-x[:,5])
v=arr('effect').mean(2)
for key,j in [('local',2),('local_equal',5),('vision',8)]:
 a,b=v[:,:,j].T
 out[key]=dict(goal=stats(a),other=stats(b),diff=stats(a-b),log=stats(np.log((a+1e-14)/(b+1e-14))))
dump('results/dose.json',out)
