from gate import *
torch.set_num_threads(4)
b=Block()
for path,T in [('strict4',labels('26_t06')),('high/main',None)]:
 b.bind('26_t06',STORE/path)
 if T is None:T=b.sc.nodes[1:]
 diffs=[];d2=[]
 for t in T:
    gold=b.sc.logits[b.sc.lookup[t]]
    v=b.run(t)
    y=b.run(t,b.prompt.detach().requires_grad_()).detach()
    f=lambda u:float((u-gold).abs().max())
    diffs.append(f(v));d2.append(f(y))
    if f(v)+f(y)>0 and len(diffs)<15:print(t,f(v),f(y),odds(y)-odds(gold),odds(v)-odds(gold))
 print(path,'no grad',Counter(diffs),'grad',Counter(d2))
