"""Reconstruct the published compact table + inverse exactly, without JPEG decoding."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import methods as m
from memory import read

def features(history):
    actions,samples=history
    rows=[]
    for i,(act,seq) in enumerate(zip(actions,samples)):
        k=i%3
        response=np.array([m.observable_response(s) for s in seq])
        tele=np.concatenate([np.eye(3)[k]]+[m.event_features(s,a,k) for s,a in zip(seq,act)])
        rows.append(dict(slot=k,scene=i//3,actions=act,samples_f=seq,resp=response,
                     tele=tele,inverse=m.response_estimate(act,response)))
    return rows

def fit(rows,y,inverse=True):
    return ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,max_features=.6,
           n_jobs=3,random_state=m.SEED).fit(m.tele_feature(rows,inverse),y.astype(float))

def predict(rows,model,inverse=True):
    return model.predict(m.tele_feature(rows,inverse))
