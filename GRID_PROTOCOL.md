# Grid stage protocol: cap strictness, inverse allocation, and reliance on the discarded direction

**Frozen 2026-12-08, before any run; design, budget and storage plan approved by the user the same day.** Any change after freezing is recorded as a deviation in the report.

- **Sources:** `~/Downloads/xsa_grid_search_plan.md` and `~/Downloads/inverse_adaptive_xsa.md` (user proposals, 2026-12-08), revised after the seed stage (`SEEDS_EXPERIMENTS_REPORT.md`).
- **Deferred:** the fine fixed-β grid (seed SD of partial removal is 0.020–0.026 nats, too large to rank nearby β on any feasible number of seeds), the matched forward/inverse sigmoid pair, the untouched test split, and grid refinement.

## Background

- **Robust on three seeds:**
  - XSA beats SA by 0.088 nats.
  - The gain is carried by the output's direction, not its norm.
  - XSA models double their raw self-alignment (0.70 vs 0.33–0.36), mostly from context.
- **Withdrawn on three seeds:** "β = 0.9 beats XSA" and "the cap beats a matched fixed β".
- **Seed noise (SD of cross-entropy):**
  - SA 0.005, XSA 0.011;
  - cap τ = 0.5 0.006;
  - fixed β = 0.9 0.020, matched β 0.026.
- **The cap τ = 0.5 recovers 0.71 of the gap on average** (0.58–0.80). It is consistently 0.018–0.039 behind XSA.

## Questions

1. **H3, cap strictness.** Does a stricter cap close the remaining gap to XSA, or does the clip itself cost something? Grid: τ ∈ {0.05, 0.10, 0.20, 0.35}, on seeds 17, 29 and 43. Existing endpoints: τ = 0 (= XSA) and τ = 0.5, both on all three seeds.
2. **H4, inverse allocation.** Where does the inverse gate β = s^γ land relative to fixed β at its realized removal, and relative to XSA? Grid: γ ∈ {0.25, 1, 4}, on seeds 17 and 29.
3. **H5, reliance on the discarded direction** (frozen checkpoints, no training). Does putting the self-component back at inference hurt XSA-trained models more than removing it hurts SA-trained models?

## Operators

Notation follows `REMOVAL_PROTOCOL.md`: u = v/max(‖v‖, ε), c = y·u, r = y − c·u, ε = 1e-12. All operators act per head, before concatenation and W_O, and add no parameters.

| Tag | `attention_type` | Output | Parameter | Seeds |
|---|---|---|---|---|
| tau005 / tau010 / tau020 / tau035 | `alignment_cap` (unchanged) | r + clip(c, ±b)·u | `alignment_tau` | 17, 29, 43 |
| gam025 / gam100 / gam400 | `inverse_gate` (**new**) | y − s^γ·c·u; position 0 → XSA | `gate_gamma` | 17, 29 |

### Inverse gate (`xsa/model.py: inverse_gate`)

- **Perpendicular strength:** s = ‖r‖ₛ/‖y‖ₛ, using `rescale_terms`' guarded norms sqrt(max(‖·‖², ε²)), clamped to [1e-4, 1] (`GATE_S_MIN`).
  - s = sin θ, where θ is the angle between y and v.
- **Gate:** β = s^γ, and z = y − β·c·u.
  - β rises with s: tokens with strong perpendicular content lose more of their self-component, and strongly self-aligned tokens keep more.
  - γ < 1 removes more; γ > 1 removes less.
- **Position 0 (time index 0) uses β = 1**, exactly XSA (user decision). This removes the confound that the ungated formula would keep all of y at the collinear first position.
- **Stabilization:** the clamp bounds the derivative γ·s^(γ−1), at most 250 at γ = 0.25. It changes the gate's value only for s < 1e-4. Gradients are not detached.
- **Zero inputs:** zero v gives c = 0, so y is unchanged. Zero y gives zero output.
- **Precision:** fp32 reductions under bf16.
- **Hashes:** `gate_gamma` is excluded from the architecture and comparison hashes, as τ and β are.
- **Tests:** `tests/test_inverse_gate.py`, 19 tests. They cover:
  - an independent per-token reference;
  - exact XSA at position 0;
  - monotonicity in s and γ;
  - the perpendicular part preserved and the sign of c kept;
  - collinear/zero cases with finite gradients;
  - float64 gradcheck;
  - bf16 and CUDA execution;
  - config validation, metadata, hashes and initialization;
  - unchanged parameters;
  - the fixed-angle identity (gate = fixed β = sin(θ)^γ);
  - the analysis' realized-removal fields;
  - exact training resume on CPU and CUDA, and resume rejection when γ changes.

## Frozen-checkpoint interventions (`xsa.grid interventions`, GPU, no training)

- **Checkpoints:** SA, XSA, β = 0.9 and τ = 0.5 for seeds 17, 29 and 43 (12 checkpoints, all kept on the cluster).
- **Native gate:** re-evaluating each checkpoint with the `evaluate.py` protocol (same 64 windows, bf16 autocast, one window at a time) must reproduce its recorded cross-entropy within 1e-4. If it doesn't, the interventions are not interpreted and collection fails.
- **Swaps** (parameters unchanged):
  1. **All layers** set to fixed removal β ∈ {0, 0.5, 0.9, 1}. β = 0 is exactly SA and β = 1 is exactly XSA (tested).
  2. **One layer at a time**, for the SA and XSA checkpoints only: one layer is swapped to the opposite endpoint and the other five stay native.
- **Reading (H5, predeclared, correlational).** Let Δ_X(β) = CE(XSA checkpoint at β) − CE(native), and Δ_S the same for SA.
  - **Consistent with reliance on the discarded direction:** on every seed, Δ_X(0.5) > Δ_S(0.5) and Δ_X(0) > Δ_S(1), and Δ_X(0.9) ≤ Δ_X(0.5) ≤ Δ_X(0).
  - **Against:** Δ_X(0.5) ≤ Δ_S(0.5) on at least 2 of 3 seeds.
  - **Otherwise:** mixed.
  - Swapping the operator is a distribution shift. Degradation is not proof that the discarded content is semantic or routed there on purpose.

## Inputs and recipe (unchanged)

- **Data:** `data/pilot-v2`, with the recorded manifest.
- **Initial states:**
  - `runs/initial/pilot-s{17,29,43}.pt`.
  - Verification checks their state hashes against the recorded seed-17 identity and the seed stage's verified hashes for seeds 29/43.
- **Recipe:**
  - pilot recipe, 2,048 updates, 67,108,864 tokens;
  - `xsa.train --seed S` gives data_seed = S + 1000 and eval_seed 2017;
  - every effective config must carry the recorded study hash (a092b866…).
- **Configs:** `configs/grid_*.json` differ from `configs/removal_tau050.json` only in method, parameter and label.
- **Reused baselines (committed records, all verified matched and complete):**
  - SA and XSA on all seeds;
  - cap τ = 0.5 on all seeds;
  - fixed β on seed 17: 0.5, 0.717, 0.75, 0.9;
  - fixed β on seeds 29/43: matched β (0.7351 / 0.7234) and 0.9.
- **Identity:** collection checks that every grid run's batch hashes, data state, initial state, data manifest and evaluation windows equal those of the same seed's SA checkpoint.

## Outcomes

- **Primary:** final token-weighted validation cross-entropy (nats/token) on the shared 64 windows.
- **Per seed:** gap recovered G = (CE_SA − CE)/(CE_SA − CE_XSA), and Δ vs XSA.
- **Across seeds:** mean, sample SD and a t interval with df = seeds − 1.
- **Realized removal** R = Σ(|c| − |c′|)/Σ|c|, pooled over tokens, heads and layers on the 64 windows:
  - the frozen matched-β rule for caps;
  - read off the gate's own output for gates;
  - R = β for fixed β.
- **Secondary:**
  - learning curves;
  - Experiment 2 statistics for every new checkpoint (raw/corrected cosine, retention, s, self/context decomposition, residual-stream cosine);
  - throughput and memory.

### Interpretation rules (fixed before results; none establishes causality)

- **Per τ vs XSA:** Δ = CE(cap) − CE(XSA) per seed.
  - "XSA better" if Δ > 0 on every seed and the mean > 0.005.
  - "Cap better" if Δ < 0 on every seed and the mean < −0.005.
  - "No consistent difference" if |mean| ≤ 0.005.
  - Otherwise "mixed".
- **H3:**
  - "Cap was too permissive" if any τ ≤ 0.35 reads "no consistent difference" or "cap better".
  - "Cap deficit persists when strict" if τ = 0.05, 0.10 and 0.20 all read "XSA better". This would point at the clip itself, e.g. its cut gradient on clipped tokens.
  - Otherwise inconclusive.
  - The τ curve (gap recovered against τ, with τ = 0 and 0.5 as endpoints) is reported descriptively.
- **H4 vs fixed β (frontier):**
  - Per seed, A = CE(gate) − CE_fixed(R), with CE_fixed piecewise-linear through that seed's fixed-β points (including SA at 0 and XSA at 1).
  - A < −0.02 on both seeds: "allocation advantage (candidate)".
  - A > +0.02 on both seeds: "allocation disadvantage (candidate)".
  - Otherwise: "not distinguishable from fixed β".
  - The 0.02 threshold is set at the fixed-β seed SD. Realized R is not controlled; the matched-pair test is deferred.
- **H4 vs XSA:** the sign rule above with a 0.010 tolerance (two seeds).
- **Selection for a later replication stage** (rule fixed now):
  - the lowest mean-CE cap τ and the lowest mean-CE γ;
  - ties within 0.005 go to the configuration closer to XSA (smaller τ, smaller γ).
  - Replication is a separate, separately approved stage.

## Resources and safety (approved 2026-12-08)

- **GPU:**
  - 18 training runs, each with walltime max(1200 s, 1.5 × profiled compute + 120 s);
  - verification (tests, benchmark, plan) 1,200 s;
  - interventions 1,200 s.
  - **Budget 26,400 GPU-s** (`evidence/grid/budget.json`). Expected actual use is about 3.7 GPU-hours.
- **CPU:** one collection, 2,400 s reserved; budget 3,000 s.
- **Storage:**
  - The project cap stays at 12 GiB.
  - **Before submission**, seven finished checkpoints are archived to `~/Desktop/old_xsa_runs` on the user's Mac (user decision):
    - seeds-{nmsa, nrxsa, bmatch}-s{29, 43};
    - removal-beta075-s17.
  - Each file's SHA-256 is verified on both sides, then only `checkpoint.pt` is removed from the cluster, and each run directory gets an `archived_checkpoint.json`. All committed records remain.
  - **One sequential training chain** (user decision), so at most one run is in flight.
  - Planned peak = disk after archiving + 18 × 359 MB + 2 × 359 MB + 128 MiB, about 11.6 GiB. Verification checks it against the cap and the home quota.
  - Finished runs drop their crash-recovery copy after the completeness check (hash recorded).
- **Chain** (`python3 -m xsa.grid_submission chain --start verify`):
  - verify gates everything (`afterok`);
  - the 18 runs are sequential and independent (`afterany`);
  - interventions need only verify, so they run beside training;
  - collection needs all training runs and the interventions (`afterok`);
  - `--kill-on-invalid-dep=yes`.
- **Checks inside each training job:** the frozen-source and plan gate; a walltime check; a completeness check (2,048 updates, frozen seed and parameter).
- **Recovery:** a failed run is resumed alone with `train --seed S --tag T --key grid-T-sS-resume1 --seconds 1200 --resume`, then `collect`.
