"""Numerical algebra checks only; these are not robot outcome experiments."""
import json,math
from pathlib import Path
# Explicit counterexample: both task losses at theta=0 equal 1.
rows=[]
for delta in [-.5,-.1,.1,.5]:
 changes=[(delta-1)**2-1,(delta+1)**2-1]
 assert not all(x<0 for x in changes)
 rows.append({'delta':delta,'task_loss_changes':changes})
# Quadratic sufficient bound equality for L=(theta-target)^2; Hessian=2.
checks=[]
for target in [-1,1]:
 for delta in [-.2,.2]:
  g=-2*target;pred=g*delta;bound=pred+delta**2;actual=(delta-target)**2-target**2
  assert abs(bound-actual)<1e-12
  checks.append({'target':target,'delta':delta,'linear_term':pred,'second_order_bound':bound,'actual':actual})
report={'scope':'algebra only','opposed_task_counterexample':rows,'smoothness_bound_check':checks,
 'interpretation':'Nonzero task/physics interaction does not imply a shared descent direction. Smooth surrogate loss guarantees require alignment exceeding curvature; they do not prove success-rate gains.'}
Path(__file__).with_name('math_checks.json').write_text(json.dumps(report,indent=2));print('math checks passed')
