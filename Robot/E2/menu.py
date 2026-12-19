"""Observable-only draft E1 trigger/menu. Does not execute any branch."""
import numpy as np


def trigger(tick, executed_actions):
    if tick == 99:
        return True
    if tick not in range(14, 100, 5) or len(executed_actions) < 10:
        return False
    g = np.asarray(executed_actions[-10:], dtype=float)[:, -1]
    if not np.isfinite(g).all():
        raise ValueError('non-finite history')
    return bool(np.ptp(g) >= .8)


def make_menu(nominal):
    nominal = np.asarray(nominal, dtype=float)
    if nominal.shape != (7,) or not np.isfinite(nominal).all():
        raise ValueError('finite seven-dimensional action required')
    rho = .5 * max(0., min(.1, 1. - np.abs(nominal[:3]).max()))
    ids = ['NOOP','X_POS','X_NEG','Y_POS','Y_NEG','Z_POS','Z_NEG']
    actions = np.tile(nominal, (7,1))
    for i in range(6):
        actions[i+1, i//2] += rho * (1 if i%2==0 else -1)
    controller_limited = actions.copy()
    controller_limited[:, :6] = np.clip(controller_limited[:, :6], -1, 1)
    seen, feasible = set(), []
    for a in controller_limited:
        key = tuple(a)
        feasible.append(key not in seen); seen.add(key)
    return dict(action_ids=np.array(ids), commanded=actions, controller_limited=controller_limited,
                feasible=np.array(feasible), rho=rho,
                frame='controller_world_xyz_pending_base_frame_verification')
