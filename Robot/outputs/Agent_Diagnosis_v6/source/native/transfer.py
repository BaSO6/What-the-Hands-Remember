"""Retrospective transfer of identical prefix rule, without asserting new test tasks."""
from choose import *
from stats import pair,store
def run():
    archive=np.load(root/'history.npz')
    rows=[];out=[]
    for dataset,n in [('Boundary',30),('Direct',20)]:
        costs=[];ids=[]
        for i in range(n):
            tag=dataset+str(i)
            f=archive[tag+'_cond']
            choices=pick(archive[tag+'_T'],f[0],f[1:])
            ids.append(choices['ids'])
            costs.append(archive[tag+'_cost'])
            for j,k in enumerate([1,2,4,96]):
                for l,name in enumerate(names):
                    ix=ids[-1][j,l]
                    rows.append(dict(panel=dataset,state=i,k=k,reads=choices['reads'][j],method=name,
                        selected=ix,cost=costs[-1][ix],best=costs[-1].min()))
        ids=np.array(ids)
        costs=np.array(costs)
        for j,k in enumerate([1,2,4,96]):
            scored=costs[np.arange(n)[:,None],ids[:,j]]
            print(dataset,k,'means',np.round(scored.mean(0)*1000,4),'hits',(scored==costs.min(1,keepdims=True)).sum(0))
            for l,name in enumerate(names[1:],1):
                out.append(dict(panel=dataset,k=k,vs=name,**pair(scored[:,0],scored[:,l],np.arange(n))))
    store(root/'transfer.csv',rows)
    store(root/'transfer_pairs.csv',out)
if __name__=='__main__':run()
