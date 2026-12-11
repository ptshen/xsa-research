# Mechanism stage report: direction versus magnitude in XSA

**Stage:** pilot scale (6 layers × 6 heads, 29.9M parameters, 67.1M training tokens), seed 17, one run per variant.
**Protocol:** `MECHANISM_PROTOCOL.md`, frozen 2026-12-07 before any run, with Revisions 1 and 2 also made before any GPU job.
**Account and code:** Insomnia account `dyf2101`, branch `mechanism-experiments`, code commit `131bcc2`.
**Evidence:** `evidence/mechanism/` and `MECHANISM_MANIFEST.json`.

## Summary

- **Direction explains XSA's gain; the magnitude cut does not.**
  - Norm-matched SA keeps SA's output direction but shrinks the output to XSA's norm. It recovers **6%** of the SA–XSA gap, and its difference from SA is not distinguishable from zero.
  - Norm-restored XSA keeps XSA's direction but restores SA's norm. It recovers **105%** of the gap, and its difference from XSA is not distinguishable from zero.
  - Under the predeclared rules this is a clean "direction" outcome: norm-matched SA is below 0.5 and norm-restored XSA is at or above 0.5.
- **Reproduction is good.**
  - The data and initialization were re-created in a new account and matched the recorded hashes exactly. All batch hashes are equal.
  - The retrained SA and XSA land within 0.001 and 0.005 nats of the recorded pilot results. Checkpoints are not bitwise identical, as expected from GPU nondeterminism.
- **Mechanism.** Models trained with XSA learn attention aggregates that are much *more* aligned with the token's own value than SA's are: mean raw cosine 0.71 versus 0.36.
  - Most of that alignment comes from **other tokens' values pointing along vᵢ**, not from attention to the token itself.
  - In XSA models, context almost never opposes self (0.1–1.2% of tokens in layers 2–6, versus 9–37% in SA).
  - So XSA removes a large, mostly context-supplied component that the network learns to put there. The trained model is not simply SA minus a small self term.
- **Caveats:**
  - One seed.
  - The intervals cover only evaluation-window resampling.
  - There is no untouched test split.
  - Experiment 2 is correlational: it compares different trained weights.

## Experiment 1: final validation cross-entropy

Metric: token-weighted held-out cross-entropy (nats/token). Intervals come from 2,000 paired-window bootstrap resamples (RNG 2026).

| Variant | Cross-entropy | Perplexity | Δ vs SA [95% CI] | Δ vs XSA [95% CI] | Gap recovered |
|---|---|---|---|---|---|
| SA | 4.8916 | 133.2 | 0 | +0.0933 [+0.079, +0.109] | 0.00 |
| XSA | 4.7982 | 121.3 | −0.0933 [−0.109, −0.079] | 0 | 1.00 |
| Norm-matched SA | 4.8859 | 132.4 | −0.0056 [−0.0137, +0.0026] | +0.0877 [+0.074, +0.103] | **0.06** |
| Norm-restored XSA | 4.7933 | 120.7 | −0.0983 [−0.115, −0.083] | −0.0049 [−0.0119, +0.0021] | **1.05** |

The training curves (`evidence/mechanism/results/curves*.png`) group into two pairs over the whole second half of training: {SA, norm-matched SA} and {XSA, norm-restored XSA}. This is not just an end-point effect.

### Secondary measures

| Variant | Training-loop seconds | Tokens/s | Peak allocated memory |
|---|---|---|---|
| SA | 546 | 123.0k | 3.87 GB |
| XSA | 609 | 110.2k | 3.98 GB |
| Norm-matched SA | 650 | 103.2k | 4.03 GB |
| Norm-restored XSA | 650 | 103.2k | 4.03 GB |

- The two controls are about 7% slower than XSA. Their norm computations run unfused in fp32. This is an implementation cost, not part of the scientific comparison.
- **Norm-restored XSA's restoration cap.** The cap is 10, and it applies when |cos(y, v)| > 0.995.
  - It is active on 6.3% of tokens on average across heads, and on up to 40% of tokens in one head.
  - On those tokens the norm is only partly restored, so "norm-restored" is exact for about 94% of tokens on average.
  - Across the analysis windows, the norm of the trained model's output relative to y (‖z‖/‖y‖) averages 0.97, against 0.57 for XSA.

## Reproduction of the recorded pilot

| | Cross-entropy, new | Cross-entropy, recorded | Difference | Max per-window difference | Batch hashes | Checkpoint bitwise |
|---|---|---|---|---|---|---|
| SA | 4.89157 | 4.89047 | +0.0011 | 0.064 | equal | no |
| XSA | 4.79822 | 4.80333 | −0.0051 | 0.068 | equal | no |

- Software, CUDA and GPU model match the recorded environment.
- The new XSA–SA gap (0.093) is close to the recorded one (0.087).
- Reruns of the same configuration differ by up to about 0.005 nats. This gives a rough scale for differences that rerun noise alone could produce. Both control differences (0.0056 and 0.0049) are at that scale.

## Experiment 2: where the self-value alignment comes from

### Method

- **Data:** 64 fixed validation windows of 512 tokens each, run in an fp32 forward pass on CPU.
- **Numerical checks:**
  - Attention weights come from an explicit reference implementation, checked against SDPA. Reconstruction error is at most 6e-7.
  - The decomposition c = c_self + c_context holds to at most 4e-7.
- **Notation:**
  - All values below are means over heads within a layer.
  - The two contributions are normalized by ‖y‖: c_self/‖y‖ = aᵢᵢ‖vᵢ‖/‖y‖, and c_context/‖y‖ = Σ_{j<i} aᵢⱼ u·vⱼ/‖y‖.
  - Retention is ‖r‖/‖y‖, the norm XSA would keep.

### Head-averaged means over all layers

| Model | Raw cos(y, v) | \|cos\| | Retention | Diagonal mass | Self / ‖y‖ | Context / ‖y‖ | Context opposes self |
|---|---|---|---|---|---|---|---|
| SA | 0.36 | 0.40 | 0.84 | 0.12 | 0.21 | 0.15 | 24% |
| XSA | 0.71 | 0.74 | 0.57 | 0.25 | 0.32 | 0.39 | 7% |
| Norm-matched SA | 0.44 | 0.53 | 0.74 | 0.18 | 0.25 | 0.19 | 21% |
| Norm-restored XSA | 0.70 | 0.75 | 0.56 | 0.17 | 0.20 | 0.50 | 8% |

### By layer (raw cos / context / self)

| Layer | SA | XSA | Norm-matched SA | Norm-restored XSA |
|---|---|---|---|---|
| 1 | 0.31 / 0.02 / 0.29 | 0.37 / 0.05 / 0.33 | −0.06 / −0.16 / 0.09 | 0.22 / 0.02 / 0.20 |
| 2 | 0.32 / 0.08 / 0.24 | 0.85 / 0.51 / 0.34 | 0.63 / 0.25 / 0.38 | 0.85 / 0.63 / 0.23 |
| 3 | 0.31 / 0.13 / 0.18 | 0.81 / 0.46 / 0.35 | 0.55 / 0.16 / 0.39 | 0.88 / 0.58 / 0.30 |
| 4 | 0.37 / 0.18 / 0.19 | 0.75 / 0.50 / 0.25 | 0.52 / 0.29 / 0.23 | 0.72 / 0.54 / 0.17 |
| 5 | 0.38 / 0.22 / 0.16 | 0.73 / 0.42 / 0.32 | 0.48 / 0.28 / 0.20 | 0.78 / 0.65 / 0.12 |
| 6 | 0.47 / 0.28 / 0.20 | 0.73 / 0.42 / 0.32 | 0.55 / 0.32 / 0.23 | 0.74 / 0.59 / 0.15 |

### By position

- At position 0, y = v by construction (raw cos 1, retention 0) in every model.
- In SA, alignment falls with position: 0.51 at positions 1–15, 0.35 at positions 256–511. Diagonal mass falls from 0.27 to 0.11.
- In XSA, alignment stays high at every position: 0.80 at positions 1–15, 0.70 at positions 256–511.

### Residual stream

- The ratio of the attention update to the block input, ‖o‖/‖x‖, is broadly similar across models: 0.22–0.39 for SA by layer and 0.26–0.49 for XSA.
- In SA, the update's cosine with the residual turns positive from layer 3 onward (+0.08 to +0.15).
- In XSA it stays negative or near zero (−0.20 to +0.04).
- In norm-restored XSA it is more negative (down to −0.35).
- The XSA family therefore writes updates that are less aligned with, or opposed to, the existing residual, rather than reinforcing it.

Plots are in `evidence/mechanism/analysis/plots_{sa_xsa,all}/`: heatmaps of raw cosine, retention and diagonal mass; source contributions by layer; and cosine distributions.

### Reading

1. **Under XSA, the model piles self-aligned content into y.** Raw alignment roughly doubles (0.36 → 0.71), and almost all of the increase comes from context: c_context rises from 0.15 to 0.39, while self rises only from 0.21 to 0.32.
   - A plausible reason: the projection removes anything along vᵢ for free, so heads can attend to tokens whose values resemble vᵢ without that content reaching the output.
   - This is consistent with, but does not prove, the "XSA lets attention specialize on *other* information" story. In the trained XSA model, the self-direction component of y functions mostly as discarded content, not as something the output uses.
2. **The magnitude reduction is not the active ingredient.**
   - Norm-matched SA shrank its output substantially: mean retention 0.74, so the output carries 26% less norm than plain SA's on average. It gained nothing.
   - Norm-restored XSA undid the shrinkage and lost nothing.
3. **Training adapted to norm-matched SA.**
   - Norm-matched SA is the confound the protocol flagged: its gradients through the scale factor were not detached.
   - It learned *more* raw alignment than SA (0.44 versus 0.36), not less. So the shrink was active, not trained away.
   - Its first layer turned to *negative* context alignment (−0.16). That reduces |cos|, and so reduces shrinkage, early in the network.
   - The control therefore really did apply a magnitude cut, and still showed no gain.
4. **Removing the direction changes what the residual stream receives.** The XSA family's updates point away from x more than SA's do. This is a residual-level difference, not just a change in head-space norms.

## Deviations and limitations

- **No A or C runs.** A(τ=0.50) and C were not retrained (Revision 1), so Experiment 2 covers only the four checkpoints of this stage.
- **Single seed.** There is one seed per variant, and the intervals ignore seed variance. The SA and XSA reruns already move by up to 0.005 nats, so the controls' small residual differences (−0.0056 and −0.0049) should not be interpreted.
- **Validation split only.** Selection and evaluation both use the validation split; no untouched test split exists. The evaluation windows share documents, so the intervals may be optimistic.
- **Restoration cap.** Norm-restored XSA does not restore the norm on the capped tokens (6% on average). An uncapped version would be numerically unstable near collinearity.
- **Gradient confound.** The controls' scale factors are differentiated, so training can respond to them, as norm-matched SA's first layer did. A detached-scale control was deliberately dropped.
- **Scale.** Results are at pilot scale only (30M parameters, 67M tokens).

## Recommended next experiment

The 2×2 design points to *direction*. Two questions follow: how much of the self-direction must be removed, and does the network need the removal to be applied hard?

- **First choice: fixed partial removal.** Use z = y − β c u with β ∈ {0.25, 0.5, 0.75}, all at seed 17 with the same recipe (3 runs, about 35 GPU-minutes).
  - If the gap recovered is roughly linear in β, the benefit tracks how much self-direction is removed.
  - If it saturates early, a small projection is enough.
  - If it appears only near β = 1, the model relies on the self-direction being removed *exactly* (the "discarded content" reading above).
  - This also connects to Direction A's alignment cap, which is a data-dependent β.
- **Second choice, to firm up the existing result:** a second seed of norm-matched SA and norm-restored XSA, given that the rerun noise scale is about 0.005 nats.

Both are outside this stage's frozen scope. Each needs a new protocol and budget approval before running.
