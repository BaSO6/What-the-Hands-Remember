"""Synthetic six-event example. No VLA or simulator inference."""
import json
import numpy as np

if __package__:
    from . import solve, check_steps
else:
    from __init__ import solve, check_steps


def problem(add_compensation=False):
    # Events 0:4 form a 2x2 block. Events 4:6 are not in the block.
    coords = np.array([[0,0], [0,1], [1,0], [1,1], [2,0], [2,1]])
    p = np.array([.125]*4+[.25]*2)
    # First edit pairs the four cells but also moves mass outside this block.
    # Second edit changes block mass. Optional third edit acts only outside.
    J = np.array([[-.04,.01],[.04,.01],[.04,.01],[-.04,.01],[.03,-.02],[-.03,-.02]])
    if add_compensation:
        J = np.column_stack((J, [0,0,0,0,.03,-.03]))
    h = np.array([0.,1.,1.,0.,0.,0.])
    def model(z):
        logits = np.log(p) + (J/p[:,None]) @ z
        weights = np.exp(logits-logits.max())
        return weights/weights.sum()
    return p,J,coords,h,model


def summary():
    out = {'data':'synthetic', 'budget':1.}
    for control in (False,True):
        p,J,x,h,model = problem(control)
        key = 'with_compensation' if control else 'without_compensation'
        row = {}
        for scope in ('absolute','conditional','full'):
            s = slice(None) if scope=='full' else slice(4)
            fit = solve(p[s],J[s],x[s],h[s],scope=scope)
            u = fit['direction']
            result = {k:fit[k] for k in ('rank','nullity','mass','unit_gain','residual_inf')}
            result['direction'] = u.tolist()
            result['global_first_order_leakage'] = float(np.max(np.abs(
                (np.vstack([x[:,k]==a for k in (0,1) for a in np.unique(x[:,k])]) @ J)@u)))
            result['full_step_checks'] = [check_steps(p,model(t*u),model(-t*u),x,h,t,'full')
                                          for t in (.1,.01,.001)]
            row[scope] = result
        out[key] = row
    return out


if __name__ == '__main__':
    print(json.dumps(summary(), indent=2, allow_nan=False))
