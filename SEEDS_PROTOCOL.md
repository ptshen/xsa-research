# Seed replication protocol: do the seed-17 findings hold on seeds 29 and 43?

**Frozen 2026-12-08, before any run; budget approved by the user the same day.** Any change after freezing is recorded as a deviation in the report.

## Why

Every result so far comes from one training seed (17). Configuration-level differences of 0.01–0.02 nats appeared between nearby settings, the same size as several reported effects, and the cap τ=0.5 result moved from 87% (recorded screen) to 58% on retraining. This stage retrains each claim on two more seeds.

## Claims under test

1. **Direction, not magnitude** (mechanism stage): norm-matched SA recovers ≈ 0% of the SA→XSA gap; norm-restored XSA ≈ 100%.
2. **β=0.9 edges XSA** (removal stage): CE(β=0.9) − CE(XSA) = −0.010.
3. **Adaptivity helps** (removal stage, candidate): CE(matched β) − CE(cap τ=0.5) = +0.012.
4. **Cap τ=0.5 recovers part of the gap** (58% here, 87% recorded).
5. **Matched β** (0.717 on seed 17): how much does it vary across seeds?

## Design

- **Seeds:** 29 and 43, predeclared as confirmation seeds in `configs/confirmation.json` before any of these results. Seed 17 enters from the committed records (mechanism 18e6a94, removal ce09ad4), unchanged.
- **Seven runs per seed:**

| Tag | Method | Config (frozen seed-17 file) |
|---|---|---|
| sa | SA | `configs/mechanism_sa.json` |
| xsa | XSA | `configs/mechanism_xsa.json` |
| nmsa | Norm-matched SA | `configs/mechanism_nmsa.json` |
| nrxsa | Norm-restored XSA | `configs/mechanism_nrxsa.json` |
| beta090 | Partial removal β=0.9 | `configs/removal_beta090.json` |
| tau050 | Alignment cap τ=0.5 | `configs/removal_tau050.json` |
| bmatch | Partial removal, β matched to this seed's tau050 | derived, `evidence/seeds/derived/bmatch-s<seed>.json` |

- **What changes with the seed** (the `xsa.train --seed` override, unchanged code):
  - initialization: `torch.manual_seed(seed)` with the seed-17 procedure (`xsa.initialize --config configs/pilot.json`), written to `runs/initial/pilot-s<seed>.pt`;
  - data order: `data_seed = seed + 1000`.
- **What stays the same:** data (`data/pilot-v2`), recipe (study hash a092b866…), evaluation windows (`eval_seed` 2017, the same 64 windows for every seed), code, hardware type (A6000).
- **Matched β:** re-derived per seed with the frozen removal-stage rule, β = Σβ_eff|c| / Σ|c| on that seed's trained tau050 model, rounded to 4 decimals. bmatch waits for its seed's tau050 (`afterok`).
- **Verification gate:** CUDA test suite; data manifest equals the record; the initialization procedure reproduces the recorded seed-17 state; each new initialization is reproducible and differs from seed 17; every effective config has the recorded study hash; per-variant throughput profile and resource plan.
- **Scheduling:** one verify job, then two parallel per-seed chains (two GPUs, the QOS limit), then one collection job.
- **Storage** (12 GiB cap, user-approved 2026-12-08): before submission, the crash-recovery copies (`checkpoint.previous.pt`) of the ten finished seed-17 runs and the 2.1 GB download cache are removed, with every hash recorded first in `evidence/seeds/freed_storage.json`. New runs drop their own copy after the completeness check (hash kept in `previous_checkpoint.json`). All final checkpoints are kept.

## Outcomes

- **Primary:** final CE on the shared windows; per seed, gap recovered = (CE_SA − CE)/(CE_SA − CE_XSA) against that seed's own SA and XSA.
- **Across seeds (n = 3):** mean, sample SD, min/max and a t interval (2 df) for every CE, gap-recovered value and contrast. Per-seed paired-window bootstrap intervals (2000 resamples, RNG 2026) are reported alongside.
- **Secondary:** Experiment 2 analysis of every new checkpoint; the cap's removed fraction per seed; curves.

## Interpretation rules (fixed before results)

- **Direction, not magnitude:** "replicates" if on every seed norm-matched SA recovers < 0.25 of the gap and norm-restored XSA > 0.75; "fails on at least one seed" if any seed has norm-matched SA > 0.5 or norm-restored XSA < 0.5; otherwise "mixed".
- **β=0.9 vs XSA** (Δ = CE(β=0.9) − CE(XSA) per seed) and **cap vs matched β** (Δ = CE(bmatch) − CE(tau050)):
  - same sign on all three seeds and |mean Δ| > 0.005 → that variant is better ("replicated");
  - |mean Δ| ≤ 0.005 → "no consistent difference";
  - otherwise "mixed".
  - Three seeds cannot give a strong significance test; the t interval is reported but the verdict uses the sign rule above.
- **Matched β:** "stable" if its range over the three seeds is ≤ 0.05, else "varies across seeds".
- **Cap τ=0.5:** mean and range of gap recovered are reported against 0.58 (seed 17, this account) and 0.87 (recorded screen); no verdict.
- If any seed's SA→XSA gap is below 0.03 nats, its gap-recovered fractions are flagged as unstable.

Out of scope: new β or τ values, loss-by-position, probes, larger models.
