from common import *
def choices(tag):
    pan=data(tag)
    def pred(ab):
        x,y=logits(pan.probe,ab)
        prob=(x.softmax(-1)[:,:,None]*y.softmax(-1)).reshape(32,2,16)
        return prob.argmax(-1)
    base=pred(None)
    rows=[]
    for seed in P['seeds']:
        for i in range(32):
            for mode in ('ordinary','swap','hard'):
                d=Design(pan,i,int(mode!='ordinary'))
                p0,p1=d.p0,d.p1
                if mode=='hard':
                    label=F.one_hot(pan.labels[i],16).double().reshape(4,4)
                    p1=torch.stack([label,label.roll((1,1),(0,1))])
                    p0=p1.flip(0)
                steps=(16,) if mode=='ordinary' else (16,64)
                left,right=[stock(d,seed,p,steps=steps) for p in (p0,p1)]
                for s in steps:
                    a,b=pred(left[s]),pred(right[s])
                    y=pan.measure(right[s])-pan.measure(left[s])
                    for q in (0,1):rows.append(frame(tag,seed,i,mode=mode,step=s,probe=q,truth=pan.labels,base=base[:,q],
                            arm0=a[:,q],arm1=b[:,q],raw_both=y[0],adjusted_both=y[1]))
        print(tag,seed,flush=True)
    pd.concat(rows).to_csv(RES/f'choices_{tag}.csv',index=False)
if __name__=='__main__':choices(sys.argv[1])
