# Discard-channel report: do trained XSA models actively use their own value direction as a discard channel?

- **Scope:** pilot scale (6 layers × 6 heads, 29.9M parameters, 67.1M tokens).
  - Phase A: probes on 12 frozen checkpoints (SA, XSA, β = 0.9, cap τ = 0.5 × seeds 17 / 29 / 43). No training.
  - Phase B: 6 new training runs (SA + off-by-one, XSA + off-by-one, XSA projecting off the previous token's value × seeds 17 / 29), compared with the existing SA / XSA runs of the same seeds.
- **Protocol:** `DISCARD_PROTOCOL.md`, frozen before any run. One deviation, made before any job ran: the reservations changed from v1 (1200 s training, 3600 s probes) to v2 (1500 s, 1800 s) within the same approved budget. The v1 chain was cancelled while held, with 0 s elapsed.
- **Account and code:** Insomnia account `dyf2101`, commit `aadf353`, jobs 14321041–14321049, all COMPLETED.
- **Evidence:** `evidence/discard/` (`probes.json`, `results/summary.json`, plots), `DISCARD_MANIFEST.json`.
- **Integrity:**
  - Every checkpoint re-evaluated to its committed cross-entropy within 1e-4.
  - The probe harness reproduced each native operator within 5.6e-5.
  - All six runs started from the verified seed initializations with the same batch order as SA.
  - The GPU test gate passed: 224 tests, 0 skipped.

Notation per head: u = v/‖v‖, c = y·u = c_self + c_context, r = y − c u. Δ = CE(probe) − CE(native), in nats/token, on the same checkpoint.

## Summary

| Question | Result | Predeclared verdict |
|---|---|---|
| **Does a "do nothing" option explain XSA's gain?** (Phase B) | SA − XSA gap 0.093 / 0.081; with off-by-one on both 0.102 / 0.075 | **No-op does not explain the XSA gain** |
| Does off-by-one help SA? | SA_null − SA: +0.012 / −0.004 | No consistent difference |
| **Is the own-token direction specific?** (Phase B) | Previous-token projection recovers 41% / 31% of the gap | **Self direction specific** |
| Does XSA rely on the removal more than SA relies on keeping it? | Full restore in XSA: +4.18 / +5.13 / +3.62; full removal in SA: +0.21 / +0.21 / +0.24 | **Yes** |
| Leakage shape | Δ at ε = 0.1 is ~1% of Δ at ε = 1 | **Smooth** (not cancellation-sensitive) |
| Context vs self restoration | Context 2.06 / 2.65 / 1.47 vs self 2.10 / 2.61 / 1.90 | Mixed (about equal) |
| Wrong-direction removal | Every wrong direction is ≥ 0.5 × full restoration damage | Token-specific removal required (but see caveat) |
| **Per-head harm vs dump size** | Spearman ρ = 0.12 / 0.25 / 0.09 | **Against** exploitation (context dump only; see post-hoc correction) |
| *Post hoc:* per-head harm vs self part / total alignment | ρ = 0.63 / 0.40 / 0.60 and 0.85 / 0.83 / 0.86 | (not predeclared) |
| *Post hoc:* self-attention a_ii | SA 0.12 / 0.11 / 0.12; XSA 0.25 / 0.25 / 0.26 | (not predeclared) |
| Attention targets aligned values | XSA − SA r(a_ij, cos v): +0.006 / +0.011 / +0.015 | No targeting difference |
| **Shared value direction** | XSA − SA common-direction share: +0.31 / +0.31 / +0.29 | **Confound present** |
| Attention sinks | SA 0.0017, XSA 0.0012 on every seed (uniform would be 0.0069) | No consistent difference: the 0.02 threshold was on the wrong scale (see post-hoc section) |
| *Post hoc:* is the off-by-one slot used? | SA + null: 5.3% / 6.5% mean, up to 39% in one head; XSA + null: 0.4% / 0.4% | (not predeclared) |

### Bottom line

1. **XSA's gain is not a "let heads do nothing" effect.**
   - Off-by-one left SA unchanged and left XSA's lead unchanged on both seeds.
   - This is not because the option went unused: SA put 5–6% of its attention on the empty slot, up to 39% in some heads, and still did not improve by the end.
   - XSA barely used it (0.4%), which suggests XSA already has its own way to output little (post-hoc section).
2. **Removing the token's own value direction is specific.**
   - Removing the previous token's direction instead recovers only about a third of the gain.
3. **Trained XSA models depend heavily on that deletion.**
   - Turning the deletion off costs 3.6–5.1 nats.
4. **The discard idea splits into two routes, with different support.**
   - **Self route (supported, post hoc):** XSA doubles attention on the token itself (a_ii 0.12 → 0.25). Under XSA that attention produces no output, so it works as an implicit attention sink. This fits XSA ignoring the explicit off-by-one slot. Per-head restoration harm tracks the self part (ρ 0.40–0.63) and total alignment (ρ 0.83–0.86).
   - **Context route (not supported):** harm does not track the context part (ρ 0.09–0.25), attention does not target aligned values, and leakage damage is smooth. The rise in context alignment is largely accounted for by a shared value direction.
   - **Neither route explains XSA's gain:** SA given an explicit sink used it and did not improve.
   - That test covers only discarding attention ("do nothing"), not discarding specific content (see Caveats).
5. **The shared direction, by itself, predicts most of XSA's high cos(y, v)** (next section).
   - A simpler account fits better: the values drift toward a shared, loss-invisible direction that XSA cancels every time, and downstream layers adapt to never seeing it.

## Shared direction vs discard channel (post-hoc analysis, not predeclared)

If every value in a head is v_i = d + n_i, with a shared part d and token-specific noise n_i, then:
- y, a weighted average of values, is about d plus averaged-down noise;
- cos(y, v_i) is then about ‖d‖/‖v‖ = √share, regardless of where the head attends.

| Model | raw cos(y, v), mean over heads | √(common-direction share) | mean pairwise value cos |
|---|---|---|---|
| SA (17 / 29 / 43) | 0.360 / 0.327 / 0.354 | 0.227 / 0.217 / 0.237 | 0.052 / 0.046 / 0.056 |
| XSA | 0.708 / 0.704 / 0.703 | 0.600 / 0.600 / 0.584 | 0.357 / 0.358 / 0.338 |
| β = 0.9 | 0.684 / 0.677 / 0.679 | 0.558 / 0.580 / 0.581 | 0.311 / 0.335 / 0.335 |
| cap τ = 0.5 | 0.700 / 0.735 / 0.716 | 0.711 / 0.727 / 0.712 | 0.504 / 0.529 / 0.505 |

- **From SA to XSA, raw cos rises by ~0.35 and √share by ~0.37.**
  - The shared direction alone accounts for essentially all of the increase.
  - SA's excess over √share (~0.12) fits its own diagonal attention (c_self/‖y‖ ≈ 0.20).
- This is a back-of-envelope argument. It assumes noise averages out and ignores attention structure, so treat it as suggestive.
- **It does not rule out a "global discard bin".**
  - A shared direction that XSA always cancels could itself serve as a constant dump that every head writes into.
  - What it argues against is the *per-token, attention-targeted* version of the hypothesis.

## Post hoc: attention sinks and use of the off-by-one slot (not predeclared)

### Attention sinks: exact values

Attention on window position 0, for queries at position ≥ 16, averaged over 64 windows and all 36 heads:

| Model | seed 17 | seed 29 | seed 43 | Strongest head |
|---|---|---|---|---|
| SA | 0.00165 | 0.00176 | 0.00171 | 0.004–0.007 |
| XSA | 0.00118 | 0.00117 | 0.00117 | ~0.004 |
| β = 0.9 | 0.00115 | 0.00118 | 0.00118 | ~0.005 |
| cap τ = 0.5 | 0.00123 | 0.00108 | 0.00116 | 0.005–0.007 |

- **Neither model has attention sinks.**
  - Uniform attention over the causal prefix would put 0.0069 on position 0 for these queries.
  - Both models put less than that. Sink heads in large models typically put most of their attention on the first token.
- **XSA is consistently about 30% lower than SA** on every seed (seed spread ~0.0001), mostly in layers 2–5. The absolute difference (~0.0005) is tiny.
- **The predeclared rule (|difference| > 0.02) could not have triggered at this scale.** It was set before the magnitudes were known. Its "no consistent difference" verdict should be read as "both models are sink-free."

### Use of the off-by-one slot

Measured after the stage, on the saved checkpoints, over the first 16 of the 64 evaluation windows (`evidence/discard/post_hoc/`). Null weight = 1 / (1 + Σ_j exp(s_ij)), for queries at position ≥ 16:

| | Mean over heads | Strongest head | Heads > 10% |
|---|---|---|---|
| SA + null, seed 17 | 5.3% | 38.8% | 9 / 36 |
| SA + null, seed 29 | 6.5% | 33.4% | 7 / 36 |
| XSA + null, seed 17 | 0.4% | 5.4% | 0 |
| XSA + null, seed 29 | 0.4% | 4.9% | 0 |

- **SA uses the slot substantially,** most in layer 2 (15% / 23% of that layer's attention).
  - So the Phase B null result is informative: SA had and used a "do nothing" option, yet ended no better than SA without it.
- **XSA uses it about 15× less.**
  - One possible reason: with a shared value direction d, a head that attends broadly gets y ≈ d, and XSA deletes most of d. The head's output is then near zero, a built-in mute.
  - If so, the shared direction is at least partly functional rather than pure drift. This is an interpretation, not a test.

### Early training

Seed 29's SA + null led SA by 0.065 at update 128 (about half of XSA's lead then). The lead shrank to −0.004 by update 2048. Seed 17 shows only a small early lead (−0.007), turning into a +0.012 deficit. A no-op option may speed early learning slightly, but it does not last at this scale. This is single-seed for the large early effect.

### Relation to attention-sink research

- **Our off-by-one is the fixed-zero-logit version** proposed by Evan Miller ("Attention Is Off By One", 2023).
  - Related designs make the null logit learnable per head. Others replace or modulate the softmax so heads can output nothing: clipped softmax and gated attention (Bondarenko et al., 2023); sigmoid output gates (Qiu et al., 2025).
- **That literature mainly reports benefits for outliers, quantization, streaming and training stability in larger or longer-trained models,** where sinks form.
  - Our models never formed sinks.
  - So these results say the no-op mechanism does not explain XSA's gain *at pilot scale*. They do not test whether no-op mechanisms matter where sinks exist.

## Post hoc: self-attention as an implicit sink, and a correction to the per-head reading (not predeclared)

### Self-attention mass

Mean diagonal attention a_ii from the committed mechanism (seed 17) and seed-stage (29, 43) analyses (`evidence/discard/post_hoc/self_attention_and_per_head.json`):

| | seed 17 | seed 29 | seed 43 | a_ii at positions 256–511 | Heads with a_ii > 0.2 | Strongest head |
|---|---|---|---|---|---|---|
| SA | 0.123 | 0.111 | 0.119 | 0.098–0.109 | 3–5 / 36 | 0.33–0.45 |
| XSA | 0.254 | 0.254 | 0.259 | 0.232–0.236 | 20–23 / 36 | 0.50–0.61 |

- **Uniform attention at positions 256–511 would give a_ii ≈ 0.003.** Both models attend to themselves far more than chance, and XSA does so twice as much as SA.
- **Under XSA, attention on the token itself contributes nothing to the output,** because the token's own value is removed.
  - So self-attention in XSA works as an implicit sink: a place to put attention weight with no effect.
- **This fits the off-by-one usage result.** SA, which lacks such an option, used the explicit null slot (5–6%); XSA, which has one, did not (0.4%).

### Correction: per-head harm does track the self part

The predeclared per-head test measured dump size as c_context/‖y‖. Recomputing on the same probe data with other measures:

| Spearman ρ(per-head restoration harm, ·) | seed 17 | seed 29 | seed 43 |
|---|---|---|---|
| c_context/‖y‖ (predeclared) | 0.12 | 0.25 | 0.09 |
| c_self/‖y‖ = a_ii‖v_i‖/‖y‖ | 0.63 | 0.40 | 0.60 |
| raw cos(y, v) | 0.85 | 0.83 | 0.86 |

- **"Per-head harm does not track dumping" holds only for the context part.**
  - Heads with a larger self part, and especially with larger total alignment, are hurt more when their own component is restored.
- **Part of this is mechanical:** a head with a larger parallel component gets a larger vector injected when it is restored. So these correlations show dependence, not purpose.

## Phase A details

### Graded restoration (all layers and heads; z = r + ε c u)

| ε kept | 0 | 0.01 | 0.05 | 0.1 | 0.25 | 0.5 | 1 |
|---|---|---|---|---|---|---|---|
| XSA s17 | 0 | −0.0001 | 0.008 | 0.041 | 0.398 | 2.16 | 4.18 |
| XSA s29 | 0 | 0.0001 | 0.010 | 0.045 | 0.469 | 2.43 | 5.13 |
| XSA s43 | 0 | 0 | 0.008 | 0.035 | 0.290 | 1.60 | 3.62 |
| SA s17 | 0.211 | 0.206 | 0.187 | 0.166 | 0.110 | 0.045 | 0 |
| β=0.9 s17 | 0.031 | 0.026 | 0.008 | 0 (native) | 0.084 | 0.886 | 3.35 |
| cap τ=0.5 s17 | 0.400 | 0.373 | 0.279 | 0.192 | 0.115 | 0.636 | 2.62 |

(Seeds 29 and 43 of SA / β = 0.9 / cap are in `results/summary.json`. SA's are within 0.03 of seed 17 at every ε. β = 0.9's are within 0.14 and the cap's within 0.59; the largest differences are at ε = 1.)

- **XSA's damage grows faster than linearly in ε**, roughly quadratically or worse.
  - This is what injecting a large unfamiliar vector looks like.
  - It is not a delicate cancellation that breaks under a 1% leak: at ε = 0.01 the effect is zero.
- **SA's curve is gentle and nearly linear.**
  - Removing the self-component from a model trained with it costs 0.21 nats, about 20× less than the reverse.
- **The β = 0.9 model sits at its native ε = 0.1 minimum.**
  - Removing the remaining 10% costs only 0.03, consistent with β = 0.9 ≈ XSA.
- **The cap model is best near ε = 0.25** (Δ ≈ 0.11 against its own adaptive native).
  - This is expected: no fixed ε reproduces a per-token cap.

### Split and wrong-direction probes (XSA checkpoints)

| | s17 | s29 | s43 |
|---|---|---|---|
| Restore all (ε = 1) | 4.18 | 5.13 | 3.62 |
| Restore context part only | 2.06 | 2.65 | 1.47 |
| Restore self part only | 2.10 | 2.61 | 1.90 |
| Remove another token's direction (shuffle) | 3.44 | 3.20 | 3.02 |
| Remove previous token's direction | 4.21 | 3.94 | 3.69 |
| Remove a random direction | 4.16 | 5.08 | 3.61 |

- **Caveat on the wrong-direction probes.**
  - They remove a different direction *instead of* u, so the full c u is left in.
  - Their damage is therefore mostly the full-restoration damage again.
  - The predeclared "token-specific" verdict follows almost automatically from the restoration result, and does not add independent evidence.
- **Shuffle is somewhat less harmful** (18% / 38% / 17% below full restoration).
  - That fits the shared-direction picture: another token's value shares d, so removing it strips part of d.
  - But previous-token removal does not show the same reduction on seeds 17 and 43, so this is weak.
- **Restoring either part alone costs about half of restoring both.**
  - Neither part dominates.

### Per-head restoration (XSA, one head at a time)

- **Individual heads cost 0.00–0.36 nats.**
  - The 36 single-head damages sum to 1.88 / 1.89 / 1.49, less than half the all-head damage (4.18 / 5.13 / 3.62).
  - Restoring many heads at once is super-additive, so the damage is collective rather than driven by a few heads.
- **Harm is essentially uncorrelated with the head's dump size c_context/‖y‖** (ρ = 0.12 / 0.25 / 0.09).
  - An actively used per-head channel predicts a strong positive correlation.

## Phase B details

| | SA | XSA | SA + null | XSA + null | XSA prev |
|---|---|---|---|---|---|
| seed 17 CE | 4.8916 | 4.7982 | 4.9033 | 4.8011 | 4.8533 |
| seed 29 CE | 4.9016 | 4.8204 | 4.8977 | 4.8227 | 4.8765 |

- **Off-by-one changes each model by at most 0.012** and leaves the gap within 0.01 of the original on both seeds.
- **SA used the slot (5–6% of attention, up to 39% per head); XSA barely did (0.4%).** See the post-hoc section.
- **XSA with the previous token's direction lands about a third of the way from SA to XSA.**
  - Deleting *some* recent-token direction helps a little; deleting the token's own direction is what gives most of the gain.
- **Training wall times were 11–13 min per run**, and compute-only times matched SA (531–595 s).

## Caveats

- **The off-by-one experiment tested only one meaning of "discard".**
  - "XSA gives heads a discard channel" can mean two things:
    1. **Discarding attention:** a head with nothing useful to say parks its attention where it produces no output (the "do nothing" or sink version).
    2. **Discarding content:** a head steers a specific unwanted part of what it gathers into the deleted direction, keeping the rest.
  - **Off-by-one tests only (1).** An empty slot can scale a head's whole output down, but it cannot remove one specific component while keeping others.
  - So the Phase B no-op verdict rules out "XSA wins because heads can do nothing". It says nothing about content discarding.
  - **(2) was tested only by the Phase A probes** (per-head harm, attention targeting, leak shape). Those are correlational and found no support.
  - **A direct test of (2)** would give SA a way to remove specific content without own-value deletion, for example a learned per-head direction that is projected out. Then check whether that closes the gap.
  - The protocol framed Phase B as a test of the discard channel without drawing this distinction. The finding that XSA has an implicit sink of its own (the self-attention result) also came from post-hoc measurement, not from the predeclared design.

- **Phase A is correlational about mechanism.**
  - Operator swaps are distribution shifts. Large restoration damage shows dependence on the deletion, not why the model depends on it.
- **Phase B has two seeds,** so its verdicts are sign agreement, not intervals.
- **The shared-direction account is a post-hoc analysis,** proposed after seeing the data. It needs its own test.
- **The sink, null-slot, self-attention and recomputed per-head measurements are also post hoc.** The models are small and form no position-0 sinks, so none of this speaks to sink behaviour at scale.

## Suggested next experiment

Train XSA variants that remove only the *shared* direction, one per head (for example, the running mean of v), instead of each token's own value.

- **If this recovers most of the SA → XSA gap,** the effect is mainly about cancelling a shared, loss-invisible component.
- **If it recovers little,** the per-token own-value removal is doing something beyond that.
- **A cheap complementary probe:** on frozen XSA checkpoints, restore only the shared-direction part of c u versus only the token-specific part.
- **To test the implicit-sink reading:** check whether XSA heads with high a_ii have near-zero output norm, and whether removing the diagonal from XSA attention makes the model use an explicit null slot.
