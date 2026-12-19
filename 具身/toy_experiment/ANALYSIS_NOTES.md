# Analysis addendum after the fixed primary run

The main generating process, seeds, model choices, history budgets, calibration rule, and toy intervention parameters remained as written in PROTOCOL.md and config.json. No test results were used to refit the monitors or change their alarm thresholds.

During interpretation, we added two constant decision controls: always intervene at the start, and never intervene. Under the original early-recovery probability of 0.8, healthy-action harm probability of 0.03, and action cost of 0.08, always intervening has lower expected cost than the calibrated monitors. This exposes a limitation of the assumed decision model and is retained as a negative result.

The cost-sensitivity plot is a post-hoc diagnostic over the same fixed alarms and recovery rules. The default cost was not changed, and no cost value selected from this plot became a new primary evaluation condition.

The source bundle includes an optional English preliminary-study paragraph. The original proposal PDF and LaTeX source were not changed.
