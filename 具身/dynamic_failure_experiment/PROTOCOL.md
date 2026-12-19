# Dynamic failure representation experiment

Written before running the new test sets. This is an intentionally diagnostic follow-up to the static-quality toy; the earlier experiment is not overwritten.

## Hypotheses and interpretation boundary

H1: Historical order and entity binding can contain information about unresolved failure states that the current observation or order-free/unbound summaries discard.

H2: Retaining uncertainty over alignment and slip pathways can improve action selection when the two pathways have an indistinguishable early prefix and different effective corrections.

H3: Updating fixed-size transition, observation, and recovery statistics from experience can improve held-out checkpoint decisions with a frozen action repertoire.

This experiment can establish a representation insufficiency result for the specified finite-state model and provide empirical evidence in that model. It cannot prove graph architectures universally necessary or superior to GRUs, validate real robot physics, or establish autonomous embodied self-improvement. The proposed structured method is an object-bound Bayesian path filter with a supplied state topology, not a learned GNN. All state labels used for training are privileged simulator annotations; they are never inference inputs and are supplied to the neural controls as training targets too.

## Dynamic process

There are two objects and five hidden states per object: normal, weak alignment precursor, weak slip precursor, unresolved alignment failure, and unresolved slip failure. Weak states share the same observation distribution. Probing can introduce a precursor; a precursor can develop into a full fault. Realigning repairs alignment faults; tightening repairs slip faults. Correct repair can fail and unnecessary repair can induce a fault. These dynamics are a finite-state load-bearing abstraction, not MuJoCo or a physical robot simulator.

Observations consist of three noisy numerical deviation channels, the observed object ID, and a logged action. A known visibility flag masks observations during pauses. Normal and partially occluded checkpoint tests share the same underlying trajectories; eight final paused steps freeze physical state. The current-observation baseline remains informative in the visible condition and becomes ambiguous under occlusion. Training includes both visible and occluded episodes. All train, development, calibration, and test episodes use disjoint random streams.

The structured filter learns action-conditioned transition probabilities and Gaussian observation distributions from training annotations. The two weak states use tied emissions so an indistinguishable prefix is not forced into a premature final class. Objects have separate belief states. The neural controls receive the same sensor/action fields, object IDs, target query, visibility flag, and phase; they are trained on the same prefix state labels. Controls include current observation, object-bound bag statistics, pooled bag statistics, and a GRU.

## Exact matched-history controls

1. Order pairs contain the same anomalous observation block and corrective-action block, in opposite order, followed by the same occluded checkpoint. The final state is computed by executing the disturbance and repair, not by reading a pair label. An order-free representation receives the same multisets, action counts, and current observation.
2. Binding pairs keep the order and all numerical observations fixed and swap which object undergoes the disturbance versus correction. An unbound representation receives the same numerical history and current observation.
3. Shared-prefix pairs use the same weak numerical observations before branching into alignment versus slip evidence. Before branching, the two causes are not identifiable from the observations. We compare the full belief policy with its hard argmax-path ablation at that prefix.

These controls are chosen to expose specific information loss, and intentionally make the information relevant. For any paired opposite labels mapped to the same representation, a deterministic binary classifier has at most 50% balanced accuracy on an equally weighted pair; it must issue the same prediction for both. Empirical results are not a discovery that the real world necessarily obeys this construction.

## Decision evaluation

At the checkpoint, the available actions are continue, realign, tighten, and a general reset/retry. Correct specific repairs succeed with probability 0.94, wrong specific repairs do not fix the other fault, unnecessary specific repair has a 0.02 chance of inducing a fault, and reset succeeds with probability 0.97. After correction, eight load steps evolve unresolved precursors into full failures; the task fails if the target has not returned to a normal load-bearing state. Counterfactual branches reuse the same random draws across methods. These are specified simulator transition rules, not measured robotic recovery capabilities.

The number of extra action steps is [0, 3, 2, 8]. The primary cost is failure probability plus 0.05 times extra steps. Report a prespecified sweep over step costs [0, 0.02, 0.05, 0.1, 0.2] without selecting a new primary cost from test results. Policies choose from learned state-conditioned action-outcome estimates. Compare every constant action, the best constant selected on development data, the learned policies, and an oracle that sees the true checkpoint state. A general reset control prevents success from being attributed to monitoring if indiscriminate resetting is already better.

## Outcomes and learning

Primary outcomes: paired-history balanced accuracy, mechanism accuracy, binary-risk AUPRC, and counterfactual expected completion cost at the checkpoint. Thresholds use separate successful checkpoint calibration cases. This is a checkpoint decision experiment, not an anytime-alarm false-positive guarantee. Compare full beliefs with hard argmax policies on shared-prefix states. Report three seeds and paired episode/pair bootstrap intervals conditional on the fitted models.

Experience curves fit the same fixed-size statistics from nested prefixes of the training set, freeze them, and evaluate the same held-out episodes. This is supervised experience-model learning using simulator state annotations and branch outcomes, not autonomous discovery of unlabelled failure knowledge. Record model parameter payload, per-object belief memory, and input history requirements separately.

## Integrity

Check split disjointness, prediction prefix causality, equality of paired discarded representations, hidden-label exclusion, shared-prefix identity, fixed model selection and thresholds before tests, saved-model replay, and agreement between analytic decision values and paired Monte Carlo branch outcomes. Save config, source hash, model parameters, per-seed outputs, figures, and interpretation including negative results.
