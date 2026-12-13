# Token-conditioned XSA output gate on FineWeb

A token-conditioned gate reduced held-out next-token cross-entropy by **0.00552 nats/token** versus XSA in a matched seed-17 pilot after 2,048 updates. This is a held-out result for one paired run. It does not measure seed-to-seed variability or establish a gain at larger scales.

## Comparison

XSA removes from each head's attention output the component parallel to the current token's value vector. The gated variant multiplies that projected output by `1 + 0.25 * tanh(dot(w, u) / sqrt(d_head))`, where `u` is the normalized current-token value, `w` is a learned vector for that layer and head, and `d_head` is the head dimension. Zero-initializing `w` starts the model at the XSA behavior. The gate adds 2,304 parameters.

The gate was selected on historical validation from a five-variant screen at 512 updates, then resumed through 1,024 and 2,048 updates on the original schedule. The final comparison used the saved XSA checkpoint at the same update. The initial common weights, data and validation identities, all 2,048 batch hashes, and token counts were checked. The holdout was evaluated only after both full-budget checkpoints were frozen.

| Population at update 2,048 | XSA | Gated XSA | Gate − XSA |
| --- | ---: | ---: | ---: |
| Historical FineWeb validation | 4.80455 | 4.79735 | −0.00720 |
| Reserved FineWeb holdout | 4.79901 | 4.79348 | −0.00552 |

All losses are in nats/token. [results.csv](results.csv) includes the selected gate's validation checkpoints as well as the full-budget holdout comparison. [holdout-windows.csv](holdout-windows.csv) contains the ordered paired losses on the 64 holdout windows without their text.

## Experiment settings

- **Hardware and precision:** one NVIDIA L4 (24 GB), BF16 autocast, PyTorch SDPA. The final gate continuation recorded PyTorch 2.11.0 with CUDA 12.8.
- **Model:** 6 transformer layers, width 384, 6 heads × 64 dimensions, context 512, zero dropout. The gated model has 29,941,248 unique parameters.
- **Training:** AdamW, peak LR `6e-4`, 64 warmup updates, cosine decay to `6e-5`, betas `(0.9, 0.95)`, weight decay `0.1` for matrix weights, gradient clip `1.0`. Eight microbatches of eight sequences gave 32,768 tokens per update, or 67,108,864 tokens processed per arm. Model, training data sampler, and evaluation seeds were 17, 1017, and 2017.
- **Source data:** [FineWeb `sample-100BT`](https://huggingface.co/datasets/HuggingFaceFW/fineweb), revision `9bb295ddab0e05d785b879661af7260fed5140fc`. The pilot used a prefix of one source parquet shard, tokenized with GPT-2 via `tiktoken` 0.9.0 and packed in source order with EOS between documents. The document-ID hash split (seed 2026, validation probability 0.0005) yielded 146,329 training documents / 99,962,616 tokens and 74 historical validation documents / 36,418 tokens.
- **Reserved evaluation:** 2,000 later FineWeb documents, excluding exact document-ID and text-hash matches to the pilot and earlier holdout. Near-duplicate and semantic overlap were not assessed. Both models were scored on the same 64 fixed 512-token windows, totaling 32,768 tokens.

[run-settings.json](run-settings.json) records the actual gate configuration, runtime versions and fingerprint hashes. These files document the experiment; they do not contain training data or model checkpoints.
