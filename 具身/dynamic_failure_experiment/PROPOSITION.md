# Conditional information-loss result

The result concerns a specified partially observed finite-state environment. It is not a theorem about the prevalence of these conditions in real robots or the universal superiority of graphs.

## Indistinguishability

Let h0 and h1 be execution histories with opposite checkpoint failure labels. Suppose a representation R maps both to the same value, R(h0) = R(h1). A deterministic classifier f(R(h)) issues the same prediction on both histories and therefore correctly labels at most one member of an equally weighted pair. Its balanced binary accuracy on the pair is at most 1/2. A randomized classifier using only R has expected accuracy at most 1/2 as well.

In the order construction, histories contain the same anomalous block and successful correction block in opposite orders, followed by the same occluded observation. The complete hidden states differ; the current visible observations and unordered event multisets coincide. A permutation-invariant summary cannot distinguish the pair. Timestamps or positional encodings that retain order are outside that invariance assumption.

In the binding construction, the numerical sequence and action order coincide but the affected object identities differ. Any representation invariant to those entity assignments cannot distinguish the pair. Object-bound models, recurrent networks, or any other representation that retains the missing relation are not subject to this ceiling.

## Decision bound

Let C(s,a) be expected failure cost plus action effort. A policy using only the identical representation must choose the same conditional action distribution for both histories. Its paired expected cost is at least

    min_a [C(s0,a) + C(s1,a)] / 2.

Randomizing actions cannot lower this minimum because expected cost is linear in the mixing probabilities. This is an optimistic lower bound: it even permits the policy to know the two states in the pair, without knowing which member it is in.

At the prespecified cost of 0.05 per extra step, the environment's expected cost table is:

| Checkpoint state | Continue | Realign | Tighten | Reset |
| --- | ---: | ---: | ---: | ---: |
| Normal | 0.00 | 0.17 | 0.12 | 0.43 |
| Alignment fault | 1.00 | 0.21 | 1.10 | 0.43 |
| Slip fault | 1.00 | 1.15 | 0.16 | 0.43 |

The normal/alignment pair has lower bound 0.190; the normal/slip pair has lower bound 0.140. Their equally weighted mixture has lower bound 0.165. The state-observing oracle costs 0.105 and 0.080 respectively, averaging 0.0925. Empirical mixtures differ slightly from exact 50/50 and are calculated in `results/information_loss_bounds.csv`.

A learned relation-preserving method that attains a cost below the information-loss bound is using information unavailable to the invariant representation. This establishes a conditional need to preserve that information. It does not select a unique architecture: a sufficiently effective GRU can preserve it too.

The simulator's transition rules, cost units, fixed observation/action menu, controlled matched histories, and training annotations are assumptions of this result. The matched traces condition on specified disturbance/repair timing and successful correction to achieve exact matching; their frequency is not claimed to reflect ordinary random execution. The experiments examine noisy observations and fitted models under those assumptions; realistic manipulation requires separate validation.
