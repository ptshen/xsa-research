# Partial-removal stage report: fixed β versus the adaptive alignment cap

- **Scope:** pilot scale (6 layers × 6 heads, 29.9M parameters, 67.1M tokens), seed 17, one run per variant.
- **Protocol:** `REMOVAL_PROTOCOL.md`, frozen before any training run, with Deviation 1 (a verification bug, fixed before training).
- **Account and code:** Insomnia account `dyf2101`, code commit `74c8d57`.
- **Baselines:** the mechanism stage's SA and XSA, with identical data, initialization and batch order (identity checked across all eight checkpoints).
- **Evidence:** `evidence/removal/`, `REMOVAL_MANIFEST.json`.

## Summary

- **Removing more of the self-direction keeps helping, and the gain arrives late.**
  - Fixed partial removal z = y − β(y·u)u recovers 4% of the SA→XSA gap at β = 0.5 and 33% at β = 0.75.
  - At β = 0.9 it recovers **111%**: it beats full XSA by 0.010 nats (95% CI [−0.017, −0.004]), and it stays below XSA's curve for the whole second half of training.
  - That is one seed, and the margin is about twice the exact-rerun noise but within the configuration-to-configuration spread seen in this stage (see Caveats). Treat it as a candidate, not a finding.
- **At matched removal, the adaptive cap beats a fixed β.**
  - The τ = 0.5 cap removes 71.7% of the total self-component on its own activations.
  - A fixed β = 0.717 trained to 4.8488, against the cap's 4.8372: Δ = +0.0116, CI [+0.0036, +0.0190].
  - Under the predeclared rule (Δ > 0.010 with the CI excluding 0) this is **"adaptivity helps (candidate)"**, just above the threshold.
- **But the cap is weaker than previously recorded.**
  - Retrained in this account, τ = 0.5 recovers 58% of the gap, not the 87% recorded in the Direction A screen (CE 4.8372 vs 4.8145, +0.023, same recipe hash).
  - τ = 0.6 recovers 42%. Neither cap comes close to XSA or to fixed β = 0.9.
- **The discard-channel hypothesis H is supported** under the predeclared rule.
  - Every fixed-β model has lower raw alignment than XSA (0.57 / 0.61 / 0.68 at β = 0.5 / 0.75 / 0.9, vs 0.71), and it falls as β decreases.
  - The caps keep alignment at XSA's level (0.70 and 0.69).

## Results

Validation cross-entropy (nats/token) with paired-window bootstrap 95% intervals (2,000 resamples, RNG 2026). "Removed" is the fraction of total self-component magnitude removed: β for fixed removal, measured on the trained model for caps.

| Variant | Removed | Cross-entropy | Gap recovered | Δ vs SA [95% CI] | Δ vs XSA [95% CI] |
|---|---|---|---|---|---|
| SA | 0 | 4.8916 | 0% | — | +0.093 [+0.079, +0.109] |
| Fixed β = 0.50 | 0.50 | 4.8879 | 4% | −0.004 [−0.009, +0.003] | +0.090 [+0.075, +0.106] |
| Cap τ = 0.60 | 0.676 | 4.8523 | 42% | −0.039 [−0.048, −0.031] | +0.054 [+0.044, +0.064] |
| Fixed β = 0.717 (matched) | 0.717 | 4.8488 | 46% | −0.043 [−0.052, −0.034] | +0.051 [+0.041, +0.061] |
| Cap τ = 0.50 | 0.717 | 4.8372 | 58% | −0.054 [−0.064, −0.045] | +0.039 [+0.031, +0.048] |
| Fixed β = 0.75 | 0.75 | 4.8607 | 33% | −0.031 [−0.039, −0.023] | +0.063 [+0.052, +0.074] |
| **Fixed β = 0.90** | 0.90 | **4.7880** | **111%** | −0.104 [−0.119, −0.090] | **−0.010 [−0.017, −0.004]** |
| XSA | 1 | 4.7982 | 100% | −0.093 | — |

Other paired comparisons:
- **Cap vs fixed β at similar removal:** cap τ = 0.5 vs fixed β = 0.75 = −0.0235, CI [−0.031, −0.016].
- **The two caps:** τ = 0.6 vs τ = 0.5 = +0.015, CI [+0.008, +0.021].

Plots: `evidence/removal/results/gap_vs_removed_fraction.png` (the dose-response figure), `curves.png` and `curves_zoom.png`.

## Predeclared readings

- **Dose-response: "intermediate".**
  - None of the predeclared shapes fit: it is not proportional, not saturating by β = 0.75, and not a threshold where β = 0.9 recovers under 0.5.
  - Descriptively, almost nothing is gained up to β = 0.5. The gain is partial around 0.7–0.75, and the full gain (overshooting XSA) arrives by β = 0.9.
- **Adaptivity: "adaptivity helps (candidate)".** Δ = +0.0116 with the CI excluding 0. This sits barely over the 0.010 line and inside this stage's configuration-to-configuration spread.
- **Cap range.**
  - τ = 0.5 → 58%, τ = 0.6 → 42% (here); τ = 0.75 → 22% (recorded, other account).
  - Gain falls steadily as τ loosens.
  - **Reproduction:** τ = 0.5 is 0.023 worse than the recorded screen. SA and XSA reproduced within 0.005 across the same two accounts, so the cap appears less reproducible than either baseline.
- **Hypothesis H: supported.**
  - Fixed-β raw alignment is below XSA's and falls with β (0.684 → 0.608 → 0.571), while the caps stay ≥ 0.6.
  - Caveat: even β = 0.5, which gains almost nothing, keeps alignment at 0.57, well above SA's 0.36.

## Experiment 2: alignment in the trained models

Head-averaged means over all layers and 64 validation windows.

| Model | Raw cos(y, v) | Self / ‖y‖ | Context / ‖y‖ | Context opposes self | Retention ‖r‖/‖y‖ |
|---|---|---|---|---|---|
| SA | 0.360 | 0.209 | 0.151 | 24% | 0.84 |
| Fixed β = 0.50 | 0.571 | 0.247 | 0.323 | 10% | 0.70 |
| Fixed β = 0.717 | 0.605 | 0.260 | 0.345 | 10% | 0.65 |
| Fixed β = 0.75 | 0.608 | 0.276 | 0.331 | 11% | 0.64 |
| Fixed β = 0.90 | 0.684 | 0.322 | 0.361 | 8% | 0.60 |
| Cap τ = 0.50 | 0.700 | 0.297 | 0.403 | 10% | 0.49 |
| Cap τ = 0.60 | 0.693 | 0.281 | 0.411 | 11% | 0.48 |
| XSA | 0.708 | 0.316 | 0.392 | 7% | 0.57 |

- Every removal model pushes content along vᵢ far more than SA does, mostly from context.
- The caps push the most context content (0.40–0.41).
- In the caps' first layer, mean alignment turns slightly negative (−0.08). That is consistent with the cap removing more when |cos| is large, so early layers learn to keep alignment low.
- Mean effective β on the caps' own tokens is 0.61 (τ = 0.5) and 0.55 (τ = 0.6). The |c|-weighted removal fractions, 0.717 and 0.676, are higher because the cap cuts the most strongly aligned tokens hardest.

## Interpretation (one seed; correlational)

1. **The useful part of XSA lies in removing nearly all of the self-component.** Half-removal does essentially nothing. The model seems to need the self-direction to be close to fully discarded before treating it as a discard channel, which fits H: leakage scales with what is dumped.
2. **Leaving a small amount (about 10%) may be better than none.** A possible reason is that a small self-signal carries some useful information, or that it eases optimization. This is the most interesting lead, and also the one most at risk from noise.
3. **Adaptivity is a second-order effect.** At matched total removal, removing per token by alignment (the cap) helped by about 0.012. Yet both caps are far behind simply removing 90–100% everywhere: the cap's bounded leak is still too much leak.

## Caveats

- **Noise is larger than the exact-rerun estimate.**
  - Fixed β = 0.717 and 0.75 differ by only 0.033 in β but by 0.012 nats, in the "wrong" direction (0.717 is better).
  - Together with the cap's 0.023 cross-account difference, this suggests configuration-level, seed-like variation of about 0.01–0.02 nats, beyond the 0.005 seen when rerunning SA/XSA.
  - Comparisons of about 0.01 (β = 0.9 vs XSA, cap vs matched β) therefore need more seeds before they are claims.
- **Single seed, validation set only** (no untouched test), pilot scale, about 2 tokens per parameter (undertrained). The window-bootstrap intervals ignore seed variance.
- **Experiment 2** compares differently trained weights; H is supported correlationally, not causally.

## Recommended next experiments

None is launched; each needs approval.

1. **Seeds for the headline comparisons.** XSA, fixed β = 0.9 and cap τ = 0.5 at two more seeds (6 runs, about 70 GPU-minutes). This settles whether β = 0.9 really beats XSA and measures seed noise directly.
2. **A fine β sweep near the top.** β ∈ {0.85, 0.95} (2 runs) to see whether the optimum below 1 is a real peak or noise.
3. **A longer-training check** of SA vs XSA vs β = 0.9, to see whether the ordering survives past early training.
