# Mechanism stage protocol: direction versus magnitude in XSA

**Frozen 2026-12-07, before any mechanism run or analysis output was viewed.** Changes after this point are recorded as deviations in the report, not silently applied.

**Revision 1 (same day, before any job ran).** The earlier stages ran in another member's Insomnia account (`pts2125`). Their data, initialization and checkpoints are not available to this account (`dyf2101`). This stage therefore does the following:
- re-creates the data and initialization, and requires them to match the recorded hashes;
- retrains SA and XSA beside the two controls;
- runs Experiment 2 on these four checkpoints instead of SA/XSA/A/C.

A(τ=0.50) and C are not retrained here.

## Questions

1. **Experiment 1:** Does XSA's gain over SA come from the *direction* of its output (removing the self-value component) or from the *magnitude* reduction that projection causes?
2. **Experiment 2:** In the four trained checkpoints of this stage (SA, XSA, norm-matched SA, norm-restored XSA), how large is raw self-value alignment, is it mostly direct self-attention or contextual values pointing along vᵢ, how does it vary by layer, head and position, and does XSA change the actual residual-stream update or only head-space norms?

Out of scope for this stage: learnable caps or β, straight-through XSA, detached-scale controls, fixed-β partial removal, B, new seeds, larger models. These are deliberately deferred.

## Experiment 1 operators

For one head and token, let y be the ordinary causal SDPA aggregate, v the current-position head value, u = v/max(‖v‖, ε), c = y·u, r = y − c·u (the XSA output), ε = `projection_eps` = 1e-12. Norms are guarded as ‖a‖ₛ = sqrt(max(‖a‖², ε²)).

| Name | `attention_type` | Output | Direction | Norm |
|---|---|---|---|---|
| SA (preserved) | `sa` | y | SA | SA |
| XSA (preserved) | `xsa` | r | XSA | XSA |
| Norm-matched SA | `norm_matched_sa` | y · min(‖r‖ₛ, ‖y‖ₛ) / ‖y‖ₛ | SA | XSA |
| Norm-restored XSA | `norm_restored_xsa` | r · ‖y‖ₛ / max(‖r‖ₛ, ‖y‖ₛ/10) | XSA | SA, if uncapped |

- For resolved inputs, ‖r‖/‖y‖ = sqrt(1 − cos²(y, v)).
- **Restoration cap is 10** (`NORM_RESTORE_CAP`). It is active when ‖r‖ < ‖y‖/10, i.e. |cos(y, v)| > 0.99499. Exact norm restoration is claimed only where it is inactive. At the first causal position y = v, so r is zero up to roundoff and the output stays near zero (as in XSA).
- Zero v follows XSA's clamped normalization: r = y, so both controls return y. Zero y returns zero. A fully collinear input to norm-matched SA returns a vector of norm ε (the norm floor), not exact zero.
- **Gradients are not detached.** The scale factors are differentiated, so gradients reach v through them. Consequence for interpretation: norm-matched SA shrinks aligned tokens, which also gives training an incentive to reduce raw alignment. This is a known confound. Raw alignment is therefore measured in the trained controls (Experiment 2 analysis of the new checkpoints) to check whether it is active. A detached-scale control was considered and dropped from this stage.
- Reductions run in fp32 under bf16 autocast; the output is cast back to the input dtype. Flash SDPA and the head layout are unchanged; no parameters are added.

## Inputs and training recipe (unchanged)

**Re-created inputs.** The CPU preparation job (`slurm/mechanism_prepare.sbatch`) repeats the recorded preparation (job 14072321):
- pinned FineWeb `sample-100BT` revision, one source shard;
- 150,000 documents, at most 100M tokens;
- split seed 2026.

It then regenerates the seed-17 initialization. The GPU gate refuses to continue unless:
- `data/pilot-v2/manifest.json` hashes to the recorded `a026487c…`. The manifest contains every shard's checksum, so this verifies the token data byte for byte.
- The loaded initialization hashes to the recorded `800499a3…`.

**Runs.** Four runs use the exact matched recipe from `configs/pilot.json`. The configs `configs/mechanism_{sa,xsa,nmsa,nrxsa}.json` differ from it only in `attention_type` and label, and a test enforces this. Shared settings:
- seed 17 / data 1017 / eval 2017;
- 2,048 updates, 67,108,864 tokens;
- the same 64 evaluation windows.

**Primary comparison.** The primary comparison uses the SA/XSA runs retrained here, so all four share one software and hardware environment.

**Reproduction check.** The retrained SA/XSA are compared with the committed original records, reporting:
- CE difference;
- maximum per-window difference;
- batch-hash equality;
- checkpoint bitwise equality.

Small differences are possible on a different node or with rebuilt packages. These are reported, not treated as failures.

## Outcomes (predeclared)

- **Primary:** final token-weighted validation CE. Report paired-window differences against SA and XSA with the B/C bootstrap (2,000 resamples, RNG 2026). This interval covers only evaluation-window variation: windows share documents, so it may be optimistic, and it does not measure seed variability.
- **Summary:** fraction of the SA–XSA gap recovered, (CE_SA − CE_variant)/(CE_SA − CE_XSA). Values may be negative or above 1. Raw differences are always reported alongside it.
- **Secondary:** curves against tokens and against time, throughput, peak memory, and restoration-cap and norm-retention rates (diagnostics plus Experiment 2 analysis of the new checkpoints).
- **Interpretation rules.** These are written down before results; none establishes causality by itself, and with one seed a result is weaker than these phrasings suggest.
  - Norm-matched SA recovers ≥ 0.5 of the gap: magnitude regulation is a candidate explanation.
  - Norm-restored XSA keeps ≥ 0.5 of the gap: direction removal is a candidate explanation.
  - Both, neither, or intermediate values: report an interaction or optimization effect. No winner is declared.

## Experiment 2 definitions

- **Inputs:** the four checkpoints of this stage; the fixed 64 validation windows (eval seed 2017), 512 tokens each; fp32 forward on CPU.
- **Attention weights:** taken from an explicit reference (identical RoPE, scale and mask) and checked against the model's SDPA aggregate. The run aborts if the relative error exceeds 1e-4.
- **Per-token decomposition:** c_total = u·y = c_self + c_context, with c_self = aᵢᵢ‖vᵢ‖ and c_context = Σ_{j<i} aᵢⱼ u·vⱼ. Contributions are normalized by ‖y‖; there is no division by c_total.
- **Other per-token measures:** raw, absolute and corrected cosine; frequency of negative alignment; ‖y‖, ‖r‖, ‖z‖ and their ratios; diagonal mass; how often context opposes self; how often context dominates.
- **A only:** cap activation and effective β = max(0, 1 − b/|c|). β is NaN when c = 0.
- **Residual level:** ‖o‖/‖x‖ and cos(o, x), where o = W_O concat(z) (no bias) and x is the block input (the pre-add residual, not the LayerNorm output). The same quantities are computed for W_O concat(y) at identical weights.
- **Exclusions:** tokens with ‖y‖ or ‖v‖ ≤ 1e-6 are counted as excluded.
- **Reporting:** counts, means and quantiles (5/25/50/75/95) per layer × head and per position bucket (0, 1–15, 16–63, 64–127, 128–255, 256–511), plus 80-bin cosine histograms.
- **Plots:** 6×6 heatmaps, signed source contributions by layer, and raw-cosine distributions.
- **Caveat:** cross-model differences reflect different trained weights.

## Resources and safety

**Budget** (`evidence/mechanism/budget.json`):
- **GPU:** 5,400 s reserved. That is four training caps of at least 1,200 s each, plus 600 s for verification and profiling. Expected actual use is about 45 minutes.
- **CPU:** 4,200 s. Environment setup 1,800 s, preparation 1,200 s, collection and analysis 1,200 s.
- **Storage:** project cap 12 GiB in the account's own 50 GiB home quota. The projected peak is about 6 GiB:
  - prepared data;
  - one cached source parquet shard;
  - initialization;
  - four retained checkpoint pairs plus one temporary.

**Environment.** The virtual environment is installed from `requirements-insomnia.lock.txt` (Python 3.11.5, torch 2.10.0+cu128). The downstream harness is excluded. The environment lives in `~/algollms/venvs/xsa-mechanism`, outside the project, with `.venv` as a symlink, so it does not count against the project cap. The installed packages are frozen to `evidence/mechanism/cluster-environment.lock.txt`.

**Job control.** Jobs run sequentially through `xsa.mechanism_submission`. Before each submission it:
- reconciles only this stage's own ledger (earlier stages' jobs belong to another account);
- refuses duplicate keys and active jobs;
- refuses to repeat setup/preparation or to skip a step;
- writes the ledger before calling `sbatch`;
- re-checks the GPU gate (127 tests, unchanged source hashes) before each training job.

**Automatic deletion.** The only automatic removal is the verification job's own fixture-only pytest temporaries.

**Compatibility.** Existing SA/XSA/A/B/C outputs, gradients and metadata are tested bit-identical against `evidence/mechanism/pre_mechanism_model.py`.

## Unattended execution and failure handling (Revision 2, before any GPU job)

After setup, the remaining steps are submitted at once as a dependency chain:

```bash
/usr/bin/python3 -m xsa.mechanism_submission chain --start prepare
```

The chain is prepare → verify → sa → xsa → nmsa → nrxsa → collect.

**Checks before anything is submitted.** The submitter checks that the whole chain fits the budget, that no key is reused, and that no job is active. It writes each ledger entry before calling `sbatch`.

**Dependencies:**
- `verify` waits for `prepare` to succeed (`afterok`).
- Every training run waits for `verify` to succeed (`afterok`) and for the previous run to finish, whether or not it succeeded (`afterany`). One GPU job runs at a time, and one failed run does not cancel the others.
- `collect` needs all four runs to succeed (`afterok`).
- With `--kill-on-invalid-dep=yes`, a failed verification cancels all training, so no GPU time is spent on an unverified setup.

**Failure guards inside the jobs:**
- **Preparation:** after a failed download, the partial directory is renamed (never deleted) and the job retries once. It refuses to run if the initialization already exists.
- **Training, at start:** each job re-runs the gate and refuses a walltime below the verified plan (`gate --tag --reserved-seconds`).
- **Training, at end:** the trainer stops cleanly 120 s before walltime (SIGUSR1) and would otherwise exit 0 with a partial run. `xsa.mechanism complete` fails the job unless the evaluation covers all 2,048 updates, so collection never sees an incomplete run.
- **Non-finite gradients** raise inside the trainer, so the job fails.

**Recovery is manual and inspected, never automatic.** A failed run keeps its latest/previous checkpoints. Resume it with:

```bash
/usr/bin/python3 -m xsa.mechanism_submission train --tag <tag> --key mech-<tag>-resume1 --seconds 1200 --resume
```

Then submit `collect`. For a cancelled chain, inspect the ledger, then re-chain from the first incomplete step with a new `--version`.

## Execution order

```bash
# On Insomnia, from ~/algollms/xsa (branch mechanism-experiments):
/usr/bin/python3 -m xsa.mechanism_submission setup --key mech-setup-v1 --seconds 1800   # failed: pip timeout (14307589)
/usr/bin/python3 -m xsa.mechanism_submission setup --key mech-setup-v2 --seconds 1800   # completed (14307600)
/usr/bin/python3 -m xsa.mechanism_submission chain --start prepare
```
