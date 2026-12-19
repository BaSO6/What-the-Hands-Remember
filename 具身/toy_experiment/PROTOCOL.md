# Prespecified toy experiment

This protocol and config.json were written before inspecting test outcomes.

## Question and scope

Can accumulating weak observations improve early warning, and does retaining which object generated an observation matter when two objects can have different hidden grasp quality?

This is a synthetic diagnostic, not a physical robot simulator. It tests evidence accumulation and entity binding. It does not implement the proposal's full learned failure-path graph, test strict temporal-order reasoning, train with MCR2, or establish autonomous self-improvement.

## Generating process

Two objects each have an independently assigned hidden good/bad quality. The queried object is chosen independently. At each of 96 steps, the sensor observes one of the two objects, alternating identities. Bad quality produces a small positive deviation that ramps up during a probe/lift/hold schedule. Gaussian autoregressive noise, object offsets, a shared episode offset, and brief benign spikes obscure the signal. The query object's hidden bad quality determines a terminal failure at step 96; it is never an input feature.

ID data use AR coefficient 0.25 and unit marginal noise. A separately generated sensor-shift test increases marginal noise to 1.25, AR coefficient to 0.55, and benign-spike frequency. It is a noise-distribution shift, not a claim of compositional or real-world transfer. Individual observations overlap substantially between outcomes.

All methods see the same raw fields: deviation, currently observed entity, query entity, elapsed time, and phase. Object IDs and query matching are available to the strong CUSUM, running-mean, and GRU controls too. Development, threshold calibration, and the two test sets contain disjoint entire trajectories generated from separate random streams. Test results never choose parameters or thresholds.

## Representations and baselines

1. Current observation with logistic readout.
2. Pooled CUSUM, ignoring object identity.
3. Query-aware CUSUM, updating only when the observed entity matches the query.
4. Query-aware running statistics, a strong constant-memory control.
5. GRU with 24 hidden units, trained on complete trajectories with a causal output at every step. The development split selects the epoch.
6. Bounded event memory: every four sensor steps produce one summary record per object. Records store time, entity, count, sum, and last value. A linear readout consumes query-specific aggregates over retained records.
7. The same event architecture with pooled, unbound aggregation.
8. The same event architecture with entity IDs randomly swapped within each completed two-object packet. All numerical node attributes and timestamps remain unchanged; no future record is used.
9. An order-free aggregate of correctly bound events, retaining means, variation, counts, and maxima but omitting trend/latest-event features.

Event variants have the same feature dimension and logistic-readout capacity. A factorial comparison of binding and ordering helps avoid attributing a sufficient-statistic benefit to a graph architecture. Retrained corruptions and test-time corruptions of a clean model are reported separately.

## Memory accounting

A record has a fixed little-endian serialization: uint16 timestamp, uint8 entity ID, uint8 sample count, float32 sum, float32 last value, totaling 12 bytes. The history capacities are 2, 4, 8, 16, 32, and 48 records. Primary event comparisons use 16 records (192 payload bytes). All variants retain exactly the same records and differ only in aggregation or entity metadata.

These are retained history payload budgets, not a claim that a Python implementation occupies that many bytes. Ring indices and partial-packet accumulation, inference scratch arrays, learned parameters, and framework overhead are separately reported. Running statistics can be substantially more compact than explicit event records. GRU hidden-state payload is 24 float32 values (96 bytes), and its model weights are reported separately. The cross-architecture comparison is not presented as equal total process memory.

## Outcomes

Every prefix predicts failure at the episode end. Alarm thresholds are chosen from maxima over entire successful calibration trajectories, with at most 5 percent of those episodes alarming. Report the realized test episode-level false-alarm rate, especially under shift, rather than calling it guaranteed 5 percent.

Report end-of-episode AUPRC, AUROC and Brier score; anytime recall and false-alarm rate; conditional lead time among detected failures; and effective lead time, assigning zero lead to missed failures. Three independent data/model seeds are reported as mean and standard deviation. Paired bootstrap differences resample test episodes within each seed; these intervals are conditional on the three fitted models.

For an explicitly assumed toy recovery mechanism, an alarm at least 12 steps before failure rescues a bad grasp with probability 0.8, a later alarm with probability 0.2, and intervention harms a good grasp with probability 0.03. An intervention costs 0.08 relative to unit failure cost. Common random draws pair methods. These assumptions illustrate decision consequences; recovery probabilities are not measured robotic capabilities. The base decision rule uses the same calibrated alarm threshold for all representations.

## Geometry control and integrity checks

Compute coding-rate reduction on normalized numerical node embeddings with observable deviation-bin groups. Entity IDs are stored separately. The binding corruption leaves this embedding matrix unchanged, so its coding rate and MCR2 are exactly invariant by construction. A utility difference demonstrates that this particular node-only diagnostic omits binding, not that all geometric diagnostics fail.

Check whole-trajectory split uniqueness, label exclusion, prefix invariance to future observation changes, correct serialization size, calibration error control, unchanged numerical node embeddings under binding corruption, and train-only normalization. Use fixed seeds and save the configuration, environment versions, model states, per-seed metrics, test predictions, and figures.
