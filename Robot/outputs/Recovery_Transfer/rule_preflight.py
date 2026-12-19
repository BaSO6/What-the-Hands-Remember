"""Exploratory headroom for two distinct future requests on archived old cohorts only."""
import csv
from pathlib import Path
import numpy as np
from memory import read

def requests(name):
    assert name in ('dev','legacy','design','tuning')
    d=np.load(f'branches/{name}.npz')
    y=d['labels'].astype(bool)
    cols=list(d['columns'])
    feat=lambda k:d['metrics'][:,:,cols.index(k)]
    A=y&(feat('max_force')<=25.)
    B=y&(feat('tilt')<=5.)
    return A,B,y,feat('max_force'),feat('tilt'),feat('lift')

def capacity(row):
    a,b=row
    return (a.any(1)&b.any(1)&~(a&b).any(1))

def main():
    out=[];sweep=[];ex=[]
    for name in ('dev','legacy','design','tuning'):
        H=read(f'data/{name}.npz')
        A,B,y,force,tilt,lift=requests(name)
        fast=y.copy()
        fast[:,10:]=False
        failed=~np.take_along_axis(y,H[0],1).any(1)
        conflict=capacity((A,B))
        for group,mask in [('all',np.ones(len(y),bool)),('four_failed',failed),('prior',~failed)]:
            n=int(mask.sum())
            yes1=int(A[mask].any(1).sum());yes2=int(B[mask].any(1).sum())
            both=int((mask&A.any(1)&B.any(1)).sum())
            d=int((conflict&mask).sum())
            common=int((A.astype(int)+B.astype(int))[mask].max(1).sum())
            assert yes1+yes2-common==d
            out.append([name,group,n,yes1,yes2,both,d,common,round(50*d/n,5)])
        for j in np.flatnonzero(conflict):
            fmt=lambda z:' '.join(map(str,np.flatnonzero(z)))
            ex.append([name,j//3,j%3,int(failed[j]),fmt(A[j]),fmt(B[j]),fmt(y[j])])
        # Exact maximum over all real-valued thresholds for fast vs. a single scalar cap.
        for title,cost in [('force',force),('tilt',tilt),('minus_height',-lift)]:
            low=np.where(y,cost,np.inf).min(1)
            high=np.where(fast,cost,np.inf).min(1)
            ok=(low<high)&np.isfinite(high)
            top=max([int((ok&(low<=v)&(v<high)).sum()) for v in low[ok]]+[0])
            sweep.append([name,'fast_vs_'+title,len(y),top,round(50*top/len(y),5)])
        top=max(int(capacity((y&(force<=f),y&(tilt<=t))).sum())
                  for f in range(10,46) for t in range(1,15))
        sweep.append([name,'force_vs_tilt_integer_grid',len(y),top,round(50*top/len(y),5)])
    for tag,cols,rows in [
       ('two_rules',['split','group','n','force_can','tilt_can','both_feasible','disjoint','best_common_total_of_2n','oracle_request_gap_pp'],out),
       ('rule_bound',['split','pair','n','max_conflicts','max_oracle_gap_pp'],sweep),
       ('rule_examples',['split','scene','slot','all_prior_failed','force_success','tilt_success','base_success'],ex)]:
        with open('development/'+tag+'.csv','w',newline='') as fp:
            w=csv.writer(fp,lineterminator='\n');w.writerow(cols);w.writerows(rows)

if __name__=='__main__':main()
