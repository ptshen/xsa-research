# Discard-channel stage protocol (frozen before submission)

**Question.** Trained XSA models raise raw cos(y, v) from ~0.35 (SA) to ~0.70, mostly through the
contextual part c_context = Σ_{j<i} a_ij u·v_j. Is this an actively used *discard channel*
(heads park unwanted content along their own value direction because XSA deletes it), or passive
drift (the loss has zero gradient along u under XSA, so the component is unconstrained)?

Notation per head: u = v/‖v‖, c = y·u = c_self + c_context, c_self = a_ii‖v_i‖, r = y − c u.
All CE numbers are the pilot evaluation (64 fixed validation windows × 512 tokens, bf16 autocast),
reported as CE(probe) − CE(native) on the same checkpoint.

## Phase A — probes on frozen checkpoints (no training)

Checkpoints: SA, XSA, β = 0.9, cap τ = 0.5, each on seeds 17, 29, 43 (12 checkpoints; hashes must
match the committed records; native re-evaluation must match within 1e-4; probe-harness endpoints
— ε=0 on XSA, ε=1 on SA, ε=0.1 on β=0.9 — must reproduce native within 1e-3).

1. **Graded restoration** (all checkpoints): z = r + ε c u, ε ∈ {0, .01, .05, .1, .25, .5, 1}, all layers/heads.
2. **Split restoration** (SA, XSA): restore only ε·c_context·u or only ε·c_self·u, ε ∈ {0.1, 1}.
3. **Wrong-direction removal** (SA, XSA): remove the component along another token's value
   (fixed derangement), the previous token's value, or a fixed random unit vector.
4. **Per-head restoration** (XSA): restore ε = 1 in one head at a time (36 heads).
5. **Geometry** (fp32 forward, per head): raw cos, c_self/‖y‖, c_context/‖y‖, mean pairwise value
   cosine, common-direction share ‖mean v‖²/mean‖v‖², Pearson r(a_ij, cos(v_i, v_j)) over causal
   pairs, attention mass on window position 0 (queries ≥ 16), residual max/median.

## Phase B — training (seeds 17, 29; pilot recipe, matched init/batches; compared with existing SA/XSA)

- `sa_null`: SA with softmax-off-by-one (a zero key/value slot every query can attend to).
- `xsa_null`: XSA with off-by-one.
- `xsa_prev`: project off the previous token's value direction (position 0: own value).

## Predeclared readings (all seeds must agree, otherwise "mixed")

| Reading | Rule |
|---|---|
| Leakage shape | sharp if Δ_XSA(ε=.1) ≥ .25·Δ_XSA(1); smooth if ≤ .1·Δ_XSA(1) |
| XSA relies more than SA | Δ_XSA(ε=1) > Δ_SA(ε=0) |
| Context vs self | context-dominant if Δ(ctx, 1) > 2·Δ(self, 1); self-dominant if reverse |
| Wrong direction | token-specific if every wrong-direction Δ ≥ .5·Δ_XSA(1); any-direction if all ≤ .1·Δ_XSA(1) |
| Per-head harm vs dump | consistent with exploitation if Spearman ρ(harm, c_context/‖y‖) ≥ .5 on all seeds; against if ρ < .2 on ≥ 2 seeds |
| Targeting | XSA − SA mean r(a_ij, cos v) > .05 |
| Shared-direction confound | XSA − SA common-direction share > .1 (present) / < .05 (absent) |
| Sinks | XSA − SA position-0 mass < −.02 (weaker) / > .02 (stronger) |
| No-op (Phase B) | candidate if (SA_null − XSA_null) < .5·(SA − XSA) on both seeds; does not explain if within ±.02 |
| Self-specificity (Phase B) | (SA − XSA_prev)/(SA − XSA) < .5 → self-specific; > .8 → any token direction works |

Caveats fixed in advance: operator swaps are distribution shifts, so Phase A is correlational
about mechanism (large restoration harm is consistent with exploitation but also with any
learned dependence on the removed subspace); two training seeds give sign agreement only, not
intervals. The grid stage (GRID_PROTOCOL.md) is deferred, not changed.
