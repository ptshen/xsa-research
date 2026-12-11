# Partial-removal stage protocol: fixed β versus the adaptive alignment cap

**Frozen 2026-12-08, before any run; budget approved by the user the same day.** Any change after freezing is recorded as a deviation in the report.

## Background

- The mechanism stage (`MECHANISM_EXPERIMENTS_REPORT.md`) found that XSA's gain comes from removing the self-value **direction**, not from the norm reduction.
- It also found that XSA-trained models put much more content along vᵢ than SA models do (raw cosine 0.71 vs 0.36), mostly from context.
- Direction A's cap (recorded screen, other account) kept 87% of the gap at τ=0.5 and 22% at τ=0.75.

## Questions

1. **Dose-response.** How much of the SA→XSA gain does a fixed partial removal z = y − β(y·u)u keep, at β ∈ {0.5, 0.75, 0.9}?
2. **Adaptivity.** At the same total amount of removal, does the token-adaptive cap beat a fixed β?
3. **Where the cap breaks.** How does τ=0.6 compare with τ=0.5 (here) and τ=0.75 (recorded)?
4. **Mechanism (correlational).** Do partial-removal models still put content along vᵢ the way XSA models do?
   - Hypothesis H ("discarded channel"): under fixed β < 1 the part along vᵢ leaks into the output in proportion to its size, so raw alignment should fall below XSA's.
   - Under the cap the leak is bounded by ‖r‖, so raw alignment can stay high.

Out of scope: learnable β or τ, new seeds, B and C, larger models.

## Operators

The notation follows `MECHANISM_PROTOCOL.md`: u = v/max(‖v‖, ε), c = y·u, r = y − c·u, ε = 1e-12.

| Tag | `attention_type` | Output | Parameter |
|---|---|---|---|
| beta050 / beta075 / beta090 | `partial_xsa` | y − β·c·u | `removal_beta` 0.5 / 0.75 / 0.9 |
| bmatch | `partial_xsa` | y − β·c·u | β derived (see below) |
| tau050 / tau060 | `alignment_cap` (unchanged) | r + clip(c, ±b)·u, b = τ‖r‖/√(1−τ²) | `alignment_tau` 0.5 / 0.6 |

- **Endpoints and equivalences:**
  - β=1 is exactly XSA's projection and β=0 is exactly y (both tested bitwise).
  - The cap equals partial removal with a per-token β_eff = max(0, 1 − b/|c|) (tested).
- **Implementation:**
  - fp32 reductions under bf16; no new parameters.
  - Existing methods stay bit-identical against `evidence/removal/pre_removal_model.py` (outputs, gradients and metadata).
  - `removal_beta` is excluded from the comparison hash, like τ, so every run shares the pilot recipe hash.

### Matched β (frozen rule)

- **When:** bmatch starts after tau050 finishes successfully (Slurm `afterok`).
- **Analysis:** its job first runs the Experiment 2 analysis on the tau050 checkpoint (64 fixed validation windows of 512 tokens, fp32, CPU).
- **The rule:**
  - β_match = Σ β_eff·|c| / Σ |c|, pooled over all tokens, layers and heads.
  - This is the fixed β that removes the same total self-component magnitude as the cap does on its own trained activations.
  - It is rounded to 4 decimals and written to `evidence/removal/matched_beta.json` and the derived config. A resume reuses it.
  - The unweighted token-mean β_eff is recorded as a secondary value.
- **Caveat:** a fixed-β model trains to its own activation distribution, so "matched" holds on the cap model's activations only.

## Inputs and recipe (unchanged)

- **Data and initialization:** `data/pilot-v2` (manifest a026487c…) and `runs/initial/pilot-s17.pt` (state 800499a3…).
- **Recipe:** pilot recipe, seed 17, 2,048 updates, 67,108,864 tokens.
- **Configs:** `configs/removal_*.json` differ from `configs/pilot.json` only in method, parameter and label. `removal_tau050.json` equals `direction_a_050.json` apart from its label.
- **Baselines:**
  - The mechanism-stage SA and XSA checkpoints (`runs/mechanism-{sa,xsa}-s17`).
  - The gate requires their evaluation records to equal the committed ones (commit 18e6a94).
  - Same account, node type, data, initialization and batch order.
- **Analysis inputs:** collection checks batch-hash and identity equality across all eight checkpoints.

## Outcomes (predeclared)

- **Primary:** final token-weighted validation cross-entropy, with paired-window differences against SA and XSA. Bootstrap: 2,000 resamples, RNG 2026.
- **Summary:** gap recovered = (CE_SA − CE)/(CE_SA − CE_XSA).
- **Secondary:** curves, throughput, memory, and Experiment 2 statistics for all eight checkpoints (adds `abs_self_component` and `removed_self_component` for caps).
- **Rerun noise:**
  - Retraining the same SA/XSA configuration moved cross-entropy by up to 0.005 nats, about 0.05 of the gap.
  - Differences under 0.005 nats are not interpreted.
- **Interpretation rules.** These are fixed before results. One seed; none establishes causality.
  - **Dose-response.** Plot gap recovered against β, with SA at 0 and XSA at 1. Label the shape as follows:
    - "proportional" if every fixed-β point is within 0.15 of β;
    - "saturating" if β=0.75 recovers ≥ 0.85;
    - "threshold" if β=0.9 recovers < 0.5;
    - otherwise "intermediate".
  - **Adaptivity.** Let Δ = CE(bmatch) − CE(tau050).
    - Δ > +0.010 with a bootstrap interval excluding 0: adaptivity helps (candidate).
    - Δ < −0.010 with the interval excluding 0: fixed β is better.
    - |Δ| ≤ 0.005: no evidence that adaptivity matters at matched removal.
    - Anything else: inconclusive.
  - **Cap range.** Report τ=0.5, 0.6 (here) and 0.75 (recorded, other account) together. tau050 is also compared with the recorded Direction A τ=0.5 cross-entropy (4.81451) as a reproduction check.
  - **Hypothesis H.**
    - Supported if every fixed-β model's head-averaged raw cos(y, v) is below XSA's (0.71) and falls as β decreases, while the cap models' raw alignment stays ≥ 0.6.
    - Contradicted if fixed-β models match XSA's alignment.
    - Otherwise mixed.

## Resources and safety (approved 2026-12-08)

- **GPU:**
  - Six training runs, each with walltime max(1200 s, 1.5 × profiled compute + 120 s), plus 600 s verification. That is 7,800 s reserved at minimum.
  - Budget 8,400 GPU-s (`evidence/removal/budget.json`). Expected actual use is about 1.2 GPU-hours.
- **CPU:** one collection of 1,200 s; budget 1,800 s.
- **Storage:**
  - The project cap stays at 12 GiB.
  - Planned peak = current disk (about 5.1 GB) + 13 × 359 MB checkpoints + 128 MiB, about 9.8 GB. Verification checks it against the cap and the home quota.
- **Unattended chain** (`python3 -m xsa.removal_submission chain --start verify`):
  - verify gates all training (`afterok`);
  - training runs are sequential and independent (`afterany`);
  - bmatch additionally needs tau050 (`afterok`);
  - collection needs all six (`afterok`);
  - `--kill-on-invalid-dep=yes`.
- **Checks inside each training job:**
  - the frozen-source and plan gate;
  - a walltime check;
  - a completeness check (2,048 updates and the frozen parameter value; a clean early stop fails the job).
- **Recovery:** a failed run is resumed alone with `train --tag <tag> --key rem-<tag>-resume1 --seconds 1200 --resume`, then `collect`.
- **Safety:** no deletion of existing evidence or checkpoints.

## Deviation 1 (2026-12-08, before any training)

- **What failed:** verification job 14310814 passed all 151 tests, then stopped at the initialization check. `architecture()` treated `removal_beta` as part of the architecture, as it already did not for τ.
- **Effect:** the six runs and collection were cancelled by dependency before starting. Training would have hit the same check.
- **Fix:** `removal_beta` is removed in `xsa/initialize.py`, the same way τ is. Two regression tests were added: every stage config matches the pilot initialization, and partial removal trains from a shared SA initial state. MIN_TESTS is now 154.
- **Budget (user-approved):**
  - Jobs that sacct confirms CANCELLED with 0 s elapsed are released from the reservation budget.
  - +600 GPU-s for a second verification (GPU 9,000; verification 1,200).
- **Unchanged:** the scientific design, operators, configs and interpretation rules. The chain is resubmitted as `v2`.
