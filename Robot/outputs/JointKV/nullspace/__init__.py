"""First-order control at fixed coordinate marginals in an orthonormal edit basis.

Each event is a disjoint sequence or an already pooled command. J contains
derivatives of absolute probabilities, never raw logits or log-scores.  Absolute
and conditional subset constraints do not imply global marginal preservation.
"""
import math
import numpy as np

_EPS = np.finfo(float).eps


# Avoid spurious floating-point flags from the Apple Accelerate matmul backend.
def mul(x,y):
    code={(1,1):"i,i->",(2,1):"ij,j->i",(1,2):"i,ij->j",(2,2):"ij,jk->ik"}
    return np.einsum(code[x.ndim,y.ndim],x,y,optimize=False)


def _array(x, ndim, name):
    a = np.asarray(x)
    if a.ndim != ndim or not a.size or a.dtype.kind not in 'fbiu':
        raise ValueError(f'{name} must be a nonempty {ndim}-D numeric array')
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f'nonfinite {name}')
    return a


def _inf(v):
    return float(np.max(np.abs(v)))


def _norm(v):
    # A norm of an event derivative near 1e-200 is not numerically zero.
    scale = _inf(v)
    return scale * float(np.linalg.norm(v / scale)) if scale else 0.


def marginal_matrix(coords):
    """Dense C for a small list of events. One block per axis, values ascending."""
    x = np.asarray(coords)
    if (not x.size or x.ndim != 2 or x.dtype.kind not in 'fbiu'
            or not np.isfinite(x).all()):
        raise ValueError('coords must be finite numeric (events, axes)')
    return np.vstack([(v[None, :] == np.unique(v)[:, None]) for v in x.T]).astype(float)


def _prob(p, scope):
    p = _array(p, 1, 'p')
    if scope not in ('full', 'absolute', 'conditional'):
        raise ValueError('scope must be full, absolute or conditional')
    mass = math.fsum(p)
    if np.any(p < 0) or not 0 < mass <= 1 + 1e-7:
        raise ValueError('expected nonnegative probabilities with mass in (0,1]')
    if scope == 'full' and abs(mass-1) > 1e-7:
        raise ValueError('full requires normalized, exhaustive probabilities')
    return (p/mass if scope == 'conditional' else p), mass


def _svd(A, vectors=False):
    scale = _inf(A)
    s = A / scale if scale else A
    if vectors:
        _, singular, vt = np.linalg.svd(s, full_matrices=False)
        return scale * singular, vt
    return scale * np.linalg.svd(s, compute_uv=False)


def project(gradient, constraints, *, epsilon=1., rtol=1e-10, atol=0.):
    """Maximize g.u subject to A.u=0 and ||u||<=epsilon.

    A has shape (constraints, edit dimensions). Each row is equilibrated to
    unit norm before rank selection. Both tolerances apply AFTER equilibration.
    A numerical null is an approximate constraint, so inspect both residuals.
    Return a unit direction unless the projected gradient is numerically zero.
    """
    if not (np.isfinite([epsilon, rtol, atol]).all() and
            epsilon >= 0 and 0 <= rtol < 1 and atol >= 0):
        raise ValueError('require finite epsilon, rtol, atol >=0 and rtol <1')
    g = _array(gradient, 1, 'gradient')
    A = _array(constraints, 2, 'constraints')
    if A.shape[1] != g.size:
        raise ValueError('mismatched edit dimensions')
    rowscale = np.max(abs(A), axis=1, keepdims=True)
    B = A / np.where(rowscale > 0, rowscale, 1.)
    B /= np.where(rowscale > 0, np.linalg.norm(B, axis=1, keepdims=True), 1.)
    vals, vt = _svd(B, vectors=True)
    cutoff = max(atol, rtol*vals[0])
    gnorm = _norm(g)
    floor = 32 * _EPS * max(B.shape) * gnorm
    # No dense D x D projector. Reprojection removes row-space roundoff.
    def evaluate(threshold):
        rank = int(np.count_nonzero(vals > threshold))
        V = vt[:rank]
        v = g - mul(V.T,mul(V,g))
        v -= mul(V.T,mul(V,v))
        gain = _norm(v)
        if rank == g.size or gain <= floor:
            gain, v = 0., np.zeros_like(g)
        return rank, gain, v
    rank, gain, v = evaluate(cutoff)
    direction = v/gain if gain else v
    u = direction * epsilon
    sensitivity = []
    for factor in (.1, 1., 10.):
        t = max(atol, factor*rtol*vals[0])
        k, w, _ = evaluate(t)
        sensitivity.append(dict(rtol=rtol*factor, rank=k, unit_gain=w))
    return dict(direction=direction, u=u, gain=float(epsilon*gain), unit_gain=gain,
                gradient=g, projected=v, gradient_norm=gnorm,
                unconstrained_gain=float(epsilon*gnorm), epsilon=epsilon,
                rank=rank, nullity=g.size-rank, cutoff=float(cutoff),
                projection_floor=floor, singular_values=vals,
                raw_singular_values=_svd(A), sensitivity=sensitivity,
                residual_inf=_inf(mul(A,u)), scaled_residual_inf=_inf(mul(B,u)),
                unit_residual_inf=_inf(mul(A,direction)), predicted_gain=float(mul(g,u)))


def solve(p, J, coords, h, scope='absolute', epsilon=1., rtol=1e-10, atol=0., extra=None):
    """Solve in a fixed orthonormal edit subspace of dimension D.

    Inputs p (n,), J (n,D), coords (n,k), scalar response h (n,). If available
    extra (r,D) adds constraints directly in edit coordinates. 'absolute'
    retains the subset's marginal masses, 'conditional' uses p/sum(p) and the
    quotient-rule Jacobian, 'full' requires an exhaustive event distribution.
    The caller is responsible for verifying exhaustiveness and causal labels.
    """
    q, mass = _prob(p, scope)
    jac = _array(J, 2, 'J')
    h = _array(h, 1, 'h')
    C = marginal_matrix(coords)
    if jac.shape[0] != q.size or h.size != q.size or C.shape[1] != q.size:
        raise ValueError('mismatched event count')
    if np.any(jac[q == 0] != 0):
        raise ValueError('a two-sided differentiable probability at zero must have zero slope')
    total = jac.sum(axis=0)
    if scope == 'full' and np.any(np.abs(total) > 1e-7*np.abs(jac).sum(axis=0)):
        raise ValueError('full-distribution J columns must sum to zero')
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        if scope == 'conditional':
            outer = q[:,None]*total[None,:]
            dq = (jac-outer)/mass
            sum_bound = (np.abs(jac)+q[:,None]*np.abs(jac).sum(axis=0))/mass
        else:
            dq, sum_bound = jac, np.abs(jac)
        A = mul(C,dq)
        g = mul(h,dq)
        # Do not amplify cancellation noise in otherwise zero rows. This floor
        # scales with the operands of each sum, never with an absolute unit.
        gamma = 8*_EPS*q.size
        tiny = np.all(abs(A) <= gamma*(mul(C,sum_bound)), axis=1)
        safe = A.copy()
        safe[tiny] = 0.
        g_error = gamma * (mul(abs(h),sum_bound))
        g_floor = _norm(g_error)
        g_used = np.zeros_like(g) if np.all(np.abs(g) <= g_error) else g
        if extra is not None:
            E = _array(extra, 2, 'extra')
            if E.shape[1] != jac.shape[1]:
                raise ValueError('extra constraints must be in edit coordinates')
            safe = np.vstack((safe, E))
        r = project(g_used, safe, epsilon=epsilon, rtol=rtol, atol=atol)
        u = r['u']
        err = _inf(mul(A,u))
        r.update(scope=scope, mass=mass, baseline=float(mul(h,q)),
                 mass_derivative=float(mul(total,u)), marginal_residual_inf=err,
                 residual_inf=max(r['residual_inf'], err),
                 unit_residual_inf=max(r['unit_residual_inf'], _inf(mul(A,r['direction']))),
                 cancellation_rows=int(np.sum(tiny & np.any(A!=0,axis=1))),
                 gradient_roundoff=g_floor, gradient=g, predicted_gain=float(mul(g,u)),
                 event_delta=mul(dq,u), raw_event_delta=mul(jac,u),
                 min_linearized_probability=float(np.min(q+mul(dq,u))))
        return r


def check_steps(p0, p_plus, p_minus, coords, h, step, scope='absolute'):
    """Actual probabilities at z and z +/- step*direction, in matched event order.

    Report both one-sided drifts as well as a central slope. A vanishing central
    derivative can hide even-order changes. For subsets, track raw mass too.
    """
    if not (np.isfinite(step) and step > 0):
        raise ValueError('positive finite step required')
    h = _array(h, 1, 'h')
    C = marginal_matrix(coords)
    (q,m),(plus,mp),(minus,mm) = [_prob(v,scope) for v in (p0,p_plus,p_minus)]
    if len({h.size,C.shape[1],q.size,plus.size,minus.size}) != 1:
        raise ValueError('mismatched event count')
    dp, dm = plus-q, minus-q
    slope = (plus-minus)/(2*step)
    return dict(scope=scope, step=step, baseline=float(mul(h,q)), slope=float(h@slope),
                plus_gain=float(h@dp), minus_gain=float(h@dm),
                marginal_slope_inf=_inf(C@slope),
                plus_drift_inf=_inf(C@dp), minus_drift_inf=_inf(C@dm),
                mass=m, mass_slope=(mp-mm)/(2*step), plus_mass_change=mp-m,
                minus_mass_change=mm-m)
