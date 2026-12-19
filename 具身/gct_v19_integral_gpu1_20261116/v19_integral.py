#!/usr/bin/env python3
"""Pure numpy, no torch, no test-outcome fitting. V16 frozen risk models.
For a cut T, rows[0:T] were measured AFTER commands 0..T-1, before command T.
Do not read rows[T:] to construct any predictor.
"""
import json
import pathlib
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent
METHODS=('integral_joint','recent5_joint','persistent_entropy','physical_weighted','risk_area','ewma10_joint','H_integral','H_recent5')

class FrozenIntegral:
    def __init__(self, root=HERE):
        root=pathlib.Path(root)
        self.params=json.loads((root/'FROZEN_JOINT_INTEGRAL.json').read_text())
        self.ref=json.loads((root/'FROZEN_SUCCESS_REFERENCE.json').read_text())
        self.thresholds=json.loads((root/'FROZEN_THRESHOLDS.json').read_text())['thresholds']
        self.means=np.array(self.params['train_means'],float)
        self.stds=np.array(self.params['train_stds'],float)
        self.coef=np.array(self.params['coef'],float)
        self.intercept=float(self.params['intercept'])
        self.task_ref=np.array(self.ref['entropy_mean_task_time'],float)
        self.Hstd=float(self.ref['entropy_std'])
        self.offset=float(self.ref['persistent_excess_offset'])
        assert self.task_ref.shape==(10,60) and self.means.shape==(6,)

    def instantaneous(self,rows):
        x=[]
        for r in rows:
            h=float(r['mean_entropy']);logp=float(r['sum_logp']);margin=float(r['min_bin_gap'])
            cmd=float(r['command_norm']);move=float(r['eef_move_m'])
            x.append([h,-logp,-margin,cmd,-move,
                 -float(np.log1p(1000*max(0.,move)/max(abs(cmd),.01)))])
        arr=np.asarray(x,float)
        if arr.ndim!=2 or arr.shape[1]!=6 or not np.isfinite(arr).all():
            raise ValueError('V19_BAD_FROZEN_FEATURES')
        return arr

    def risk(self,six):
        six=np.asarray(six,float)
        norm=np.clip((six-self.means)/self.stds,-10,10)
        z=float(norm@self.coef+self.intercept)
        return float(1/(1+np.exp(-np.clip(z,-50,50))))

    def scoring(self,rows,task,cut):
        if not (0<=int(task)<10 and 5<=cut<=60 and len(rows)>=cut):
            raise ValueError('V19_PREFIX_INVALID')
        x=self.instantaneous(rows[:cut]);h=x[:,0]
        mu=self.task_ref[int(task),:cut]
        joint=self.risk(x.mean(axis=0))
        recent=self.risk(x[-5:].mean(axis=0))
        persistent=float(np.maximum(0,(h-mu)/self.Hstd-self.offset).mean())
        # Explicit finite-difference physical progress after earlier actions.
        # Distances at t are measured after action t. No hindsight or future states.
        phys=np.zeros(cut);dist_change=[]
        for i in range(1,cut):
            prev=rows[i-1];cur=rows[i]
            if any(key not in prev or key not in cur for key in ('eef_target_distance_m','target_goal_distance_m')):
                raise ValueError('V19_MISSING_REAL_PHYSICS')
            d1=float(cur['eef_target_distance_m'])-float(prev['eef_target_distance_m'])
            d2=float(cur['target_goal_distance_m'])-float(prev['target_goal_distance_m'])
            phys[i]=max(0,h[i])*(max(d1,0.)+max(d2,0.)) * 1000.
            dist_change.append([d1,d2])
        # Area under the prefix-risk curve (not misinterpreted as calibrated probability).
        risk_steps=np.array([self.risk(x[:i].mean(axis=0)) for i in range(1,cut+1)])
        weights=2**(-np.arange(cut-1,-1,-1)/10.)
        d={'integral_joint':joint,'recent5_joint':recent,'persistent_entropy':persistent,
           'physical_weighted':float(phys.mean()),'risk_area':float(risk_steps.mean()),
           'ewma10_joint':self.risk(np.average(x,axis=0,weights=weights)),
           'H_integral':float(h.mean()),'H_recent5':float(h[-5:].mean()),
           'eef_further_mm':float(sum(max(0,z[0]) for z in dist_change)*1000),
           'goal_further_mm':float(sum(max(0,z[1]) for z in dist_change)*1000),
           'end_eef_target_m':float(rows[cut-1]['eef_target_distance_m']),
           'end_target_goal_m':float(rows[cut-1]['target_goal_distance_m']),
           'risk_last1':float(risk_steps[-1]),
           'risk_first5':float(risk_steps[4]),
           'cut':cut,'time_steps_read':cut,'future_used':False}
        th=self.thresholds.get(str(cut))
        d['thresholds']={
          'integral_joint':float(th['integral_joint_oof_p90_success']),
          'recent5_joint':float(th['recent5_joint_in_sample_p90_success']),
          'persistent_entropy':float(th['persistent_entropy_in_sample_p90_success'])} if th is not None else {}
        d['alerts']={k:(bool(d[k]>d['thresholds'][k]) if th is not None else False)
                     for k in ('integral_joint','recent5_joint','persistent_entropy')}
        d['threshold_calibrated_for_cut']=th is not None
        return d


def selftest():
    m=FrozenIntegral()
    row=dict(mean_entropy=.3,sum_logp=-.8,min_bin_gap=1.3,command_norm=.7,eef_move_m=.01,
             eef_target_distance_m=.2,target_goal_distance_m=.3)
    rr=[dict(row) for _ in range(60)]
    a=m.scoring(rr,task=0,cut=40)
    assert set(a['alerts'])=={'integral_joint','recent5_joint','persistent_entropy'}
    assert abs(a['physical_weighted'])<1e-12
    rr2=[dict(r) for r in rr];rr2[41]['mean_entropy']=999
    assert m.scoring(rr2,0,40)==a, 'FUTURE_INFO_LEAK'
    rr3=[dict(r) for r in rr];rr3[3]['eef_target_distance_m']=.23
    assert m.scoring(rr3,0,40)['physical_weighted']>0.
    assert 0<a['integral_joint']<1
    print('V19_INTEGRAL_TEST_OK',json.dumps({'joint40':a['integral_joint'],'persistence40':a['persistent_entropy'],'alerts':a['alerts']}))

if __name__=='__main__':selftest()
