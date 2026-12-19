"""Development diagnostic only. Two possible objective IDs after a single write.

Uses archived legacy data, no policy or analysis below is invoked in the new P0.
"""
from pathlib import Path
import csv,json
import numpy as np
import action_model as M
import baseline as B
from memory import read
from rule_preflight import requests,capacity

def main():
    names=['legacy','design','tuning']
    t=read('data/dev.npz')
    tr=requests('dev')
    hs=[read('data/'+a+'.npz') for a in names]
    h=tuple(np.concatenate(z) for z in zip(*hs))
    rows=B.features(h);d=B.features(t)
    q={}
    for target,y in zip(['force','tilt'],tr[:2]):
        b=B.fit(d,y.astype(float));b.n_jobs=1
        scores={'original':B.predict(rows,b)}
        x=M.inputs(t,True)[0];xt=M.inputs(h,True)[0]
        scores['flat200']=M.score_direct(M.direct_model(x,y,200),xt)
        for w,i,a in [(1,1,1),(0,1,1),(1,0,1),(1,1,0)]:
            scores['W%dI%dA%d'%(w,i,a)]=M.Reader(w,i,a).fit(t,y.astype(float)).scores(h)[1][0]
        q[target]=scores
    s=0;counts=[];cases=[]
    for tag,hist in zip(names,hs):
        A,B1,y,_,_,_=requests(tag)
        n=len(y);j=np.arange(n)
        failed=~np.take_along_axis(y,hist[0],1).any(1)
        mixed=capacity((A,B1))
        for key in q['force']:
            fg=q['force'][key][s:s+n];tg=q['tilt'][key][s:s+n]
            u=fg.argmax(1);v=tg.argmax(1);shared=(fg+tg).argmax(1)
            split=A[j,u].astype(int)+B1[j,v].astype(int)
            pooled=A[j,shared].astype(int)+B1[j,shared].astype(int)
            for sub,mask in [('all',np.ones(n,bool)),('four_failed',failed)]:
                den=int(mask.sum())
                counts.append([tag,sub,key,den,int(split[mask].sum()),int(pooled[mask].sum()),
                    round(50*(split[mask]-pooled[mask]).sum()/den,4),
                    int((mask&(u!=v)).sum()),int((mask&mixed).sum()),int((mask&mixed&(split==2)).sum()),
                    int((mask&A[j,u]).sum()),int((mask&B1[j,v]).sum())])
            for t0 in np.flatnonzero(mixed):
                cases.append([tag,t0//3,t0%3,key,u[t0],v[t0],int(A[t0,u[t0]]),int(B1[t0,v[t0]]),int(failed[t0])])
        s+=n
    with open('development/two_rule_readers.csv','w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow(['split','group','model','n','with_rule_of_2n','shared_of_2n','rule_vs_shared_pp','different_choices',
                    'disjoint','both_disjoint_correct','force_success','tilt_success'])
        w.writerows(counts)
    with open('development/two_rule_cases.csv','w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow(['split','scene','slot','model','force_action','tilt_action','force_success','tilt_success','prior_all_failed'])
        w.writerows(cases)
if __name__=='__main__':main()
