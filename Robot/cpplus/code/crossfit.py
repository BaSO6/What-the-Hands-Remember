from base import *
torch.use_deterministic_algorithms(True)
def run():
 start=time.perf_counter()
 excl=set()
 for sc,e,ix in scopes():
  for n in range(1,5):
   excl.update(tuple(sorted(e+j)) for j in itertools.combinations(np.unique(T[ix]),n))
 orig=dict(np.load(I/'gru.npz'));lin=dict(np.load(I/'linear.npz'))
 cache={};log=[];saved={};spl=[];total=0;mx=0
 for jj,e in enumerate(sorted(excl,key=lambda v:(len(v),v))):
  tr=trainix(e);te=np.setdiff1d(id40,tr);key=tags(e)
  spl.append(dict(excluded=key,train_ids=tr,predicted_ids=te))
  x=features(a,tr,'Current');d=desc(x);w=weights(T[tr]);cw=np.broadcast_to(w[:,None]/7,Y[tr].shape)
  b,_=fit(d[tr],Y[tr],cw,True);saved[key+'_S']=b
  v=expit(d[te]@b)
  cache[key+'_S']=v
  target=torch.tensor(Y[tr],dtype=torch.float32)
  w=w*(1+Y[tr,0]);w=torch.tensor(w/w.sum(),dtype=torch.float32)
  for length in [1,8]:
   seq,tc=tensors(a,tr,length)
   tc[:,np.array(e)]=0
   for sd in seeds:
    k=key+f'_{length}_{sd}'
    torch.manual_seed(sd);net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.015,weight_decay=.01,foreach=False)
    for epoch in range(60):
     l=nn.functional.binary_cross_entropy_with_logits(net(seq[tr],tc[tr]),target,reduction='none')
     loss=(w*l.mean(1)).sum();opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():p=net(seq[te],tc[te]).sigmoid().numpy()
    cache[k]=p;total+=1
    for nm,vv in net.state_dict().items():saved[k+'_'+nm]=vv.numpy()
    if len(e)==1 or len(e)==2 and 2 in e:
     sc='all' if len(e)==1 else 'no02'
     valid=te if sc=='all' else te[T[te]!=2]
     hit=np.isin(te,valid)
     old=orig[f'{sc}|task|GRU{length}s{sd}|W'][valid]
     mx=max(mx,float(abs(p[hit]-old).max()))
     assert np.array_equal(choice(p[hit],'z'),choice(old,'z'))
     assert np.max(abs(lin[sc+'|task|Current|S'][valid]-v[hit]))<1e-6
  if (jj+1)%25==0:print(jj+1,len(excl),round(time.perf_counter()-start,2),flush=True)
  if (jj+1)%100==0 or jj+1==len(excl):
   savep(M/f'cf_{jj//100}.npz',saved);saved.clear()
 savep(M/'cf_scores.npz',cache);write(M/'splits.json',spl)
 write(O/'crossfit.json',dict(seconds=time.perf_counter()-start,splits=len(excl),n_gru=total,n_linear=len(excl),gap_vs_old=mx))
if __name__=='__main__':run()
