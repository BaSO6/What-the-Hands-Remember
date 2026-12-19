"""Combine the E1 decoder, directional teacher forcing and local physical contrasts.

This computes probabilities of *in-band* command events under the full unmasked
LM distribution. It never renormalizes on the grid, a menu, or the 2x2 table.
"""
from itertools import product
import numpy as np
from four_cell import project_four_cell
from interactions import CELLS, contrast, local_vectors


def command_score(scorer, grid, command, *, layer, kind, direction, h):
    """Aggregate all 31744..31999 paths for one 7-component env.step command."""
    a = np.asarray(command, dtype=float)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError('need a finite 7D command')
    tokens = np.arange(grid.vocab-grid.n,grid.vocab)
    _,decoded = grid.decode(np.repeat(tokens[:,None],7,axis=1))
    groups = [tokens[decoded[:,j]==a[j]].tolist() for j in range(7)]
    if any(not g for g in groups):
        raise ValueError('command has no exact in-band preimage')
    paths = [scorer.directional((*prefix,groups[6][0]),terminal_ids=groups[6],
                                layer=layer,kind=kind,direction=direction,h=h)
             for prefix in product(*groups[:6])]
    combined = {k:np.logaddexp.reduce([r[k] for r in paths]) for k in ('logp','minus','plus')}
    score = sum(np.exp(r['logp']-combined['logp'])*r['score'] for r in paths)
    fd = (combined['plus']-combined['minus'])/(2*h)
    return dict(**combined,score=score,finite_difference=fd,prefixes=len(paths),
                last_ids=len(groups[6]))


def link_table(scorer, grid, table, commands, control, *, layer, kind, direction, h):
    """Evaluate one table. Caller must first verify the scorer's source image and prompt.

    Inputs are one row of data/tables.csv, an id-keyed dictionary built from
    data/commands.jsonl and the matched physics/<world>.json. h and direction
    are shared by all four cells. The four-cell total excludes all other mass.
    """
    if not control['local_ok'] or control['world']!=table['world'] or int(table['tick'])!=control['tick']:
        raise ValueError('invalid or mismatched physics replay')
    records = control['responses']
    contrast(table,records,commands,control)
    keys = [table[k] for k in CELLS]
    points = [records[k] for k in keys]
    pos,rot,grip = local_vectors(points)
    features = np.column_stack([pos,rot,grip,[int(bool(r['touch'])) for r in points]])
    scores = [command_score(scorer, grid, commands[k]['action'],layer=layer,kind=kind,
                            direction=direction,h=h) for k in keys]
    logp = [r['logp'] for r in scores]
    ana = project_four_cell(logp,[r['score'] for r in scores],features)
    fd = project_four_cell(logp,[r['finite_difference'] for r in scores],features)
    return dict(ids=keys, events=scores, order=('dx','dy','dz','rx','ry','rz','q1','q2','touch'),
                analytic=ana,finite_difference_of_logp=fd)
