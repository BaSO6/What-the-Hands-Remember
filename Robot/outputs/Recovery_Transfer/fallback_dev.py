"""Postmortem only. Can one fall back to the nearest-position rule without an oracle?

The three inputs are archived earlier cohorts, not the prospective test set.
Deliberately includes an impossible hindsight chooser to distinguish room from performance.
"""
from pathlib import Path
import numpy as np
import csv
from memory import read
from action_model import Reader,geometry,POS,D

def dev():
    h=read('data/dev.npz'); y=np.load('data/dev_y.npz')['y'].astype(float)
    whole=Reader().fit(h,y)
    pose=Reader(I=False).fit(h,y)
    rows=[]
    for d in ('legacy','design','tuning'):
        t=read(f'data/{d}.npz')
        z=np.load(f'data/{d}_y.npz')['y'].astype(bool)
        a,x,k,r=geometry(t)
        i=np.arange(len(z))
        f=~np.take_along_axis(z,a,1).any(1)
        _,(v,_,_)=whole.scores(t)
        _,(v0,_,_)=pose.scores(t)
        u=v.argmax(1)
        b=10+np.abs(r[:,None]+10-POS).argmin(1)
        w=z[i,u]
        b_win=z[i,b]
        gap=v[i,u]-v[i,b]
        channel_gain=gap-(v0[i,u]-v0[i,b])
        any_contact=(x[:,:,:,4:6].max((1,2,3))>.2)
        touched=((D[u,None]==D[a])&(x[:,:,:,4:6].min(3).max(2)>.2)).any(1)
        no_direct_support=~touched
        # All switching features are historical, except the explicitly marked oracle.
        tests={'full':np.zeros(len(z),bool),'nearest':np.ones(len(z),bool),
            'zero_recorded_touch':~any_contact,'no_direct_support':no_direct_support,
            'no_response_advantage':channel_gain<=0,
            'weak_margin':gap<.1,
            'both_unprobed':(~(D[u,None]==D[a]).any(1))&(~(D[b,None]==D[a]).any(1)),
            'oracle_do_not_deploy':b_win&~w}
        for label,mask in [('all',np.ones(len(z),bool)),('failed',f)]:
            for name,rule in tests.items():
                s=mask&rule&(b!=u)
                gain=int((s&b_win&~w).sum())
                harm=int((s&w&~b_win).sum())
                rows.append([d,label,name,int(mask.sum()),int(s.sum()),gain,harm,gain-harm,
                    int((mask&w).sum())+gain-harm])
    with open('development/fallback.csv','w',newline='') as fp:
        out=csv.writer(fp,lineterminator='\n')
        out.writerow(['dataset','subset','switch','n','changes','gains','harms','net','successes'])
        out.writerows(rows)

if __name__=='__main__':dev()
