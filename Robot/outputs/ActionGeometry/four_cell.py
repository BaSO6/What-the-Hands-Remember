"""Local dependence between two action coordinates in a sampled policy."""

import numpy as np


def project_four_cell(logp, score, responses):
    """Project a directional probability change onto one 2 x 2 interaction.

    Use the order 00, 01, 10, 11 throughout. Each cell is a distinct complete
    action sequence at the same state with the other coordinates fixed.
    logp (4,) contains absolute natural log probabilities under the full policy,
    including all autoregressive conditionals. score (4,) contains their
    directional derivatives for the SAME internal perturbation. Renormalizing
    on the four cells changes the scale of the result.

    responses (4,) or (4, k) are fixed conditional means of a scalar or vector
    measured after actually executing each decoded command. Missing cells,
    mismatched commands, or changed initial states prevent identification of
    that physical contrast. The caller must verify these conditions. Positive
    probabilities are required for the Fisher projection.

    For c = (1, -1, -1, 1), alpha*c preserves both one-coordinate margins.
    It minimizes sum((p*score - alpha*c)**2 / p). The numerator of alpha
    is the derivative of log(p00*p11 / (p01*p10)).

    Returns a dict. 'projected' = alpha * 'contrast' is the interaction's
    contribution to the response derivative. 'four_cell_total' also includes
    'residual', which can change the margins and cell mass. Both the total
    and Fisher information here omit all other sequences. Overlapping tables
    need not be orthogonal. This is a tangent decomposition, with no guarantee
    that the pure interaction is attainable by a cache perturbation.
    """
    lp, s, h = (np.asarray(x, dtype=np.float64) for x in (logp, score, responses))
    if lp.shape != (4,) or s.shape != (4,):
        raise ValueError("logp and score must each have shape (4,)")
    if h.ndim not in (1, 2) or h.shape[0] != 4 or not h.size:
        raise ValueError("responses must have shape (4,) or (4, k) with k > 0")
    if not all(np.isfinite(x).all() for x in (lp, s, h)):
        raise ValueError("all four log probabilities, scores and responses must be finite")
    if lp.min() < np.log(np.finfo(np.float64).tiny):
        raise ValueError("a cell probability is below the float64 normal range")
    if lp.max() > 0 or np.exp(lp).sum() > 1 + 1e-12:
        raise ValueError("absolute cell probabilities must sum to at most one")

    c = np.array([1., -1., -1., 1.])
    p = np.exp(lp)
    dp = p * s
    odds_slope = c @ s
    # Scale the reciprocal sum by the smallest probability to avoid overflow.
    alpha = p.min() * (odds_slope / (p.min() / p).sum())
    contrast = c @ h
    return {
        "cell_mass": p.sum(),
        "mass_derivative": dp.sum(),
        "log_odds_derivative": odds_slope,
        "alpha": alpha,
        "contrast": contrast,
        "projected": alpha * contrast,
        "four_cell_total": dp @ h,
        "residual": (dp - alpha * c) @ h,
        "projected_fisher": alpha * odds_slope,
        "four_cell_fisher": dp @ s,
    }
