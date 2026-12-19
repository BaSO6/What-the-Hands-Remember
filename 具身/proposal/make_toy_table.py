"""Regenerate the native LaTeX table from verified seed-level toy results."""
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
with (ROOT / 'toy_evidence' / 'metrics_all_seeds.csv').open() as stream:
    rows = list(csv.DictReader(stream))
methods = [
    ('current', 'Current-observation MLP'),
    ('bag_pooled', 'Unbound bag MLP'),
    ('bag_bound', 'Object-bound bag MLP'),
    ('gru', 'GRU'),
    ('filter', 'Object-bound path filter'),
]
lines = [r'\begin{tabular}{lrr}', r'\hline',
         r'Representation & Order pairs & Binding pairs \\', r'\hline']
for method, label in methods:
    cells = []
    for split in ['order_pairs', 'binding_pairs']:
        selected = [r for r in rows if r['method'] == method and r['split'] == split]
        assert len(selected) == 3 and len({r['seed'] for r in selected}) == 3
        assert all(int(float(r['episodes'])) == 1600 for r in selected)
        values = [100 * float(r['risk_accuracy']) for r in selected]
        cells.append(f'${mean(values):.1f}\\pm{stdev(values):.1f}$')
    lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
lines += [r'\hline', r'\end{tabular}']
(ROOT / 'toy_accuracy_table.tex').write_text('\n'.join(lines) + '\n')
print('Generated table from three verified seeds and 800 pairs per contrast per seed.')
