# Seed replication report: do the seed-17 findings hold on seeds 29 and 43?

- **Scope:** pilot scale (6 layers × 6 heads, 29.9M parameters, 67.1M tokens). Seven variants × two new seeds = 14 runs. Seed 17 enters from the committed mechanism (18e6a94) and removal (ce09ad4) records.
- **Protocol:** `SEEDS_PROTOCOL.md`, frozen before any run. No deviations.
- **Account and code:** Insomnia account `dyf2101`, commit `2c9c43c`.
- **Evidence:** `evidence/seeds/`, `SEEDS_MANIFEST.json`.

## Summary

| Claim (seed 17) | Seeds 17 / 29 / 43 | Predeclared verdict |
|---|---|---|
| **Direction, not magnitude** | Norm-matched SA gap recovered: 0.06 / −0.16 / 0.15. Norm-restored XSA: 1.05 / 1.01 / 1.02 | **Replicates** |
| **β = 0.9 edges XSA** (−0.010) | Δ vs XSA: −0.010 / +0.008 / +0.002, mean −0.0001 | **No consistent difference** |
| **Adaptivity helps** (+0.012) | Δ = CE(matched β) − CE(cap): +0.012 / +0.016 / −0.020, mean +0.003 | **No consistent difference** |
| **Matched β** (0.717) | 0.717 / 0.735 / 0.723, range 0.018 | **Stable** |
| **Cap τ = 0.5** gap recovered (0.58) | 0.58 / 0.75 / 0.80, mean 0.71 | (no verdict, by design) |

- **XSA beats SA on every seed.** The gap is 0.093 / 0.081 / 0.089 nats, mean 0.088 (t-95% [0.073, 0.103]).
- **The direction-vs-magnitude result is the robust finding.**
  - Norm-restored XSA lands within 0.005 of XSA on every seed.
  - Norm-matched SA lands within 0.014 of SA on every seed.
- **The two partial-removal claims do not replicate.** Both were single-seed effects of about 0.01, and the spread across seeds is larger:
  - β = 0.9's seed SD is 0.020 nats;
  - matched β's seed SD is 0.026.
  - "β = 0.9 beats XSA" and "the cap beats a matched fixed β" should both be withdrawn. Fixed β = 0.9 and XSA are indistinguishable at this scale, with mean gap recovered 1.00.
- **Partial removal is noisier across seeds than SA or XSA.**
  - Seed SD of cross-entropy: SA 0.005, XSA 0.011, cap 0.006, β = 0.9 0.020, matched β 0.026.
  - On seed 43, matched β (0.7234) recovered 103% of the gap, better than that seed's β = 0.9 run. Its curve leads XSA from update ~1280 to the end, so this is not an end-point artifact.
- **The cap is more reproducible than it looked.** Its seed SD (0.006) is as small as SA's. Seed 17 (58%) was its worst seed; the original screen's 87% is within the range of the other seeds (75%, 80%).

## Results

Validation cross-entropy (nats/token) on the shared 64 windows (32,768 targets). Across seeds: n = 3, sample SD, t interval with 2 df.

| Variant | Seed 17 | Seed 29 | Seed 43 | Mean | SD | Mean gap recovered |
|---|---|---|---|---|---|---|
| SA | 4.8916 | 4.9016 | 4.9001 | 4.8978 | 0.0054 | 0 |
| XSA | 4.7982 | 4.8204 | 4.8112 | 4.8099 | 0.0112 | 1 |
| Norm-matched SA | 4.8859 | 4.9146 | 4.8865 | 4.8957 | 0.0164 | 0.02 |
| Norm-restored XSA | 4.7933 | 4.8200 | 4.8097 | 4.8077 | 0.0134 | 1.02 |
| Fixed β = 0.9 | 4.7880 | 4.8283 | 4.8132 | 4.8098 | 0.0203 | 1.00 |
| Cap τ = 0.5 | 4.8372 | 4.8405 | 4.8287 | 4.8355 | 0.0061 | 0.71 |
| Matched fixed β | 4.8488 | 4.8568 | 4.8084 | 4.8380 | 0.0259 | 0.68 |

Per-seed contrasts (CE difference; negative means the first variant is better):

| Contrast | Seed 17 | Seed 29 | Seed 43 | Mean [t-95%] |
|---|---|---|---|---|
| XSA − SA | −0.0933 | −0.0812 | −0.0889 | −0.0878 [−0.103, −0.073] |
| Norm-matched SA − SA | −0.0056 | +0.0130 | −0.0136 | −0.0021 [−0.036, +0.032] |
| Norm-restored XSA − XSA | −0.0049 | −0.0005 | −0.0014 | −0.0023 [−0.008, +0.004] |
| β = 0.9 − XSA | −0.0102 | +0.0079 | +0.0020 | −0.0001 [−0.023, +0.023] |
| Matched β − cap | +0.0116 | +0.0163 | −0.0203 | +0.0025 [−0.047, +0.052] |
| Cap − XSA | +0.0390 | +0.0201 | +0.0176 | +0.0256 [−0.004, +0.055] |

- Per-seed paired-window bootstrap intervals (2,000 resamples, RNG 2026) are in `evidence/seeds/results/summary.json` (`per_seed_rows`). They measure evaluation-window noise only.
- Plots:
  - `evidence/seeds/results/gap_by_seed.png`: gap recovered per seed and variant;
  - `curves_zoom-s29.png` and `curves_zoom-s43.png`;
  - `evidence/seeds/analysis/plots_all/`.

### Matched β per seed

| Seed | Cap's removed fraction = matched β | Unweighted token-mean β_eff |
|---|---|---|
| 17 | 0.7170 | (recorded in removal stage) |
| 29 | 0.7351 | 0.635 |
| 43 | 0.7234 | 0.608 |

- Each seed's β was derived from that seed's own trained cap checkpoint with the frozen rule, Σβ_eff|c| / Σ|c|.
- The cap removes nearly the same share of the self-component on every seed (range 0.018). Its token-level behaviour is stable even though the matched fixed-β runs trained to very different losses.

## Mechanism statistics (Experiment 2 analysis, new seeds)

Head-averaged over all layers, on the same 64 windows.

| Model | Raw cos(y, v), seeds 17 / 29 / 43 | Context / ‖y‖ (29 / 43) | Self / ‖y‖ (29 / 43) | Context opposes self (29 / 43) |
|---|---|---|---|---|
| SA | 0.36 / 0.33 / 0.35 | 0.12 / 0.15 | 0.20 / 0.20 | 29% / 24% |
| XSA | 0.71 / 0.70 / 0.70 | 0.39 / 0.38 | 0.32 / 0.32 | 8% / 6% |
| Norm-matched SA | 0.44 / 0.51 / 0.49 | | | |
| Norm-restored XSA | 0.70 / 0.69 / 0.69 | | | |
| Fixed β = 0.9 | 0.68 / 0.68 / 0.68 | | | |
| Cap τ = 0.5 | 0.70 / 0.74 / 0.72 | 0.41 / 0.42 | 0.32 / 0.30 | 9% / 10% |
| Matched fixed β | 0.61 / 0.64 / 0.64 | 0.34 / 0.37 | 0.30 / 0.27 | 8% / 8% |

Seed-17 values are recomputed from the committed analysis files (`evidence/removal/analysis/`, `evidence/mechanism/analysis/`).

- **XSA-trained models double their self-alignment on every seed** (0.70–0.71 vs SA's 0.33–0.36). The increase is mostly contextual: context/‖y‖ is 0.38–0.39 vs 0.12–0.15.
- **The discard-channel pattern behind hypothesis H holds on the new seeds.**
  - Fixed-β models sit below XSA's alignment (β = 0.9: 0.68; matched β: 0.64).
  - Cap models sit at or above it (0.72–0.74).
  - This is descriptive only; the removal-stage rule was not re-applied as a verdict here.
- **The loss results show this alignment ordering does not decide loss.** On seed 43, the matched-β model has the lowest alignment of the removal variants and the best loss.

## What changes in the overall story

1. **Holds on three seeds:**
   - XSA beats SA by about 0.088 nats;
   - the gain is carried by the output's direction, not its norm;
   - XSA models route much more context content along vᵢ.
2. **Withdrawn:**
   - "fixed β = 0.9 beats XSA";
   - "the adaptive cap beats a matched fixed β".
   - Both were within the seed-to-seed spread of partial-removal runs.
3. **Revised:** the cap at τ = 0.5 recovers about 71% of the gap on average (58–80%). It is consistently behind XSA (by 0.018–0.039 on every seed), and consistently stable.
4. **Implication for the grid stage (`GRID_PROTOCOL.md`, draft):**
   - Single-seed differences of 0.01–0.02 between partial-removal configurations are now known to be within seed noise (SD 0.02–0.026).
   - A one-seed grid can locate broad trends, but cannot rank nearby β or γ values. Its interpretation thresholds should be revisited before freezing.

## Verification and provenance

- **Verification job 14316539:**
  - 172/172 CUDA tests passed (0 skipped, 0 failures);
  - the data manifest equals the record;
  - the initialization procedure reproduces the recorded seed-17 state (800499a3…);
  - the new initial states differ from seed 17 and are reproducible (s29 ea506111…, s43 a9a8e1f5…);
  - every effective config has the recorded study hash (a092b866…).
- **Collection:**
  - checks seed, data seed, completeness (2,048 updates, 67,108,864 tokens) and the frozen parameter value for each run;
  - records checkpoint SHA-256s in `evidence/seeds/results/identity.json`.
  - The derived matched-β configs (`evidence/seeds/derived/`) carry 0.7351 and 0.7234. The verification-time plan in `verification.json` shows a β = 0.5 placeholder for bmatch, because the value is derived at run time.
- **Jobs** (all COMPLETED, exit 0):
  - verify 14316539;
  - seed 29: 14316540–14316546;
  - seed 43: 14316547–14316553;
  - collect 14316554.
  - About 2.6 GPU-hours actual (sum of elapsed), within the 19,800 GPU-s reservation. Collection took 305 CPU-s.
- **Storage:**
  - 7.0 GiB at collection, under the 12 GiB cap.
  - The crash-recovery copies and the download cache were removed before submission, with hashes in `evidence/seeds/freed_storage.json`.
  - Five older seed-17 checkpoints (mechanism nmsa/nrxsa; removal β = 0.5, matched β, τ = 0.6) were later archived to the user's Mac after SHA-256 verification. The cluster run directories keep `archived_checkpoint.json`.

## Limitations

- **Three seeds** give a weak test. The verdicts use the predeclared sign/magnitude rules, and the t intervals (2 df) are wide.
- **Seed 17 came from a different collection path** (committed records from earlier stages) than seeds 29/43, though with the same code path for training and evaluation.
- **Validation only:** the same 64 windows were used for earlier selection, and no untouched test split exists. Windows share documents, so the bootstrap intervals are optimistic.
- **The seed changes both initialization and data order,** so the two sources of variance are not separated.
- **Pilot scale only.**
