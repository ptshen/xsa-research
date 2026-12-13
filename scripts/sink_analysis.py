"""Per-layer analysis of why cos(y_i, v_i) grows with depth and where attention mass goes.

For each checkpoint, over held-out windows, per layer (mean over heads / tokens, positions >= 16
for attention-mass statistics so position 0 is a real "first token" choice):

Residual stream (block input x):
  res_norm          mean ||x||
  res_common        ||mean_t x||^2 / mean_t ||x||^2       shared (token-independent) component
  ln_common         same for LN(x), what W_q/W_k/W_v actually see
  max_over_median   max |x_d| / median |x_d|               massive-activation indicator
  attn_writes / mlp_writes   share of the NEXT block's residual mean (projected on its
                    direction) written by this block's attention / MLP output
Values and aggregate:
  v_common          ||mean_t v||^2 / mean_t ||v||^2 (per head)
  cos_yv, self, context   cos(y,v) = self + context (as in the mechanism report)
  context_from_mean (mass on j<i) (m_<i . u_i) / ||y||, with m_<i = mean_{j<i} v_j: the context
                    term predicted by the mean of earlier values alone (if this matches `context`, the shared direction
                    explains the depth trend; the remainder is attention targeting similar values)
Attention mass:
  first             mass on window position 0 (classic sink)
  self, prev        mass on j = i and j = i - 1
  null              mass on the null slot (null types only)
  top1              mass on the single largest key
  entropy           normalized entropy H / log(i + 1)
Head output:
  out_over_res      ||W_O,h z_h|| / ||x||   (near zero = dormant head)

  python scripts/sink_analysis.py --data data/cpu-pilot --checkpoints runs/cpu-pilot/s29/*/checkpoint.pt \
      --output runs/cpu-pilot/analysis-s29.json --windows 32
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xsa.data import TokenData  # noqa: E402
from xsa.model import GPT, ModelConfig, running_mean  # noqa: E402
from xsa.train import load_checkpoint  # noqa: E402

KEYS = ["res_norm", "res_common", "ln_common", "max_over_median", "attn_writes", "mlp_writes", "v_common", "cos_yv",
        "self_term", "context", "context_from_mean", "first", "self", "prev", "null", "top1", "entropy", "out_over_res"]


def common_share(x):
    """||mean_t x||^2 / mean_t ||x||^2 along dim -2, averaged over leading dims."""
    return float((x.mean(-2).square().sum(-1) / x.square().sum(-1).mean(-1).clamp_min(1e-30)).mean())


def attention_weights(q, k, attn):
    """Full weight matrix over [null?, keys] actually used by this layer's operator."""
    t = q.size(-2)
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
    idx = torch.arange(t)
    causal = idx[None, :] <= idx[:, None]
    mode = attn.exclusion
    null_types = ("sa_null", "xsa_null")
    if mode in ("mask", "mask_null"):
        causal = idx[None, :] < idx[:, None]
        if mode == "mask":
            causal = causal.clone(); causal[0, 0] = True
    s = s.masked_fill(~causal, -float("inf"))
    if mode == "mask_null" or attn.cfg.attention_type in null_types:
        s = torch.cat((torch.zeros_like(s[..., :1]), s), -1)
        w = s.softmax(-1)
        return w[..., 1:], w[..., 0]
    return s.softmax(-1), torch.zeros(s.shape[:-1])


@torch.no_grad()
def analyse(checkpoint, data, windows, device="cpu"):
    state = load_checkpoint(checkpoint, device)
    cfg = state["config"]
    model = GPT(ModelConfig(**cfg["model"])).to(device)
    model.load_state_dict(state["model"]); model.eval()
    tokens = TokenData(data, "val", cfg["model"]["seq_len"])
    locations = tokens.fixed_windows(cfg["train"]["eval_windows"], cfg["eval_seed"])[:windows]
    L = len(model.blocks)
    acc = [{k: [] for k in KEYS} for _ in range(L)]
    captured = {}

    def attn_sink(layer):
        def sink(q, k, v, y, z):
            captured[layer] = (q, k, v, y, z)
        return sink

    for i, b in enumerate(model.blocks):
        b.attn.diagnostic_sink = attn_sink(i)
    q_from = 16
    for loc in locations:
        x_tok, _ = tokens.batch([loc])
        x = model.drop(model.ln_emb(model.wte(x_tok.to(device))))
        stream = []
        for i, block in enumerate(model.blocks):
            a = acc[i]
            h = block.ln_1(x)
            attn_out = block.attn(h)
            mid = x + attn_out
            mlp_out = block.mlp(block.ln_2(mid))
            stream.append((x, attn_out, mlp_out))
            # residual stream
            a["res_norm"].append(float(x.norm(dim=-1).mean()))
            a["res_common"].append(common_share(x))
            a["ln_common"].append(common_share(h))
            ab = x.abs().flatten()
            a["max_over_median"].append(float(ab.max() / ab.median().clamp_min(1e-30)))
            # attention internals
            q, k, v, y, z = captured[i]
            w, null_mass = attention_weights(q, k, block.attn)
            t = q.size(-2)
            a_ii = w.diagonal(dim1=-2, dim2=-1)
            u = F.normalize(v, dim=-1)
            yn = y.norm(dim=-1).clamp_min(1e-12)
            self_vec = a_ii if block.attn.exclusion is None else torch.zeros_like(a_ii)
            self_term = self_vec * v.norm(dim=-1) / yn
            cos = (y * u).sum(-1) / yn
            # mean of strictly earlier values, mean_{j<i} v_j (position 0 has none: zeros)
            m = torch.cat((torch.zeros_like(v[..., :1, :]), running_mean(v)[..., :-1, :]), -2)
            others = w.sum(-1) - a_ii   # mass on j < i (excludes null)
            ctx_mean = others * (m * u).sum(-1) / yn
            sl = slice(q_from, None)
            a["v_common"].append(common_share(v))
            a["cos_yv"].append(float(cos[..., 1:].mean()))
            a["self_term"].append(float(self_term[..., 1:].mean()))
            a["context"].append(float((cos - self_term)[..., 1:].mean()))
            a["context_from_mean"].append(float(ctx_mean[..., 1:].mean()))
            a["first"].append(float(w[..., sl, 0].mean()))
            a["self"].append(float(a_ii[..., sl].mean()))
            a["prev"].append(float(w[..., sl, :].diagonal(offset=q_from - 1, dim1=-2, dim2=-1).mean()))
            a["null"].append(float(null_mass[..., sl].mean()))
            a["top1"].append(float(w[..., sl, :].max(-1).values.mean()))
            pos = torch.arange(q_from, t, dtype=w.dtype)
            ent = -(w[..., sl, :].clamp_min(1e-30).log() * w[..., sl, :]).sum(-1) / (pos + 1).log()
            a["entropy"].append(float(ent.mean()))
            wo = block.attn.c_proj.weight.view(-1, block.attn.cfg.n_heads, block.attn.cfg.head_dim)  # [d, h, hd]
            per_head = torch.einsum("bhtd,ehd->bhte", z, wo).norm(dim=-1)                          # [b, h, t]
            a["out_over_res"].append(float((per_head / x.norm(dim=-1)[:, None, :]).mean()))
            x = mid + mlp_out
        # who writes the shared residual direction of the next block's input
        for i, (xin, ao, mo) in enumerate(stream):
            nxt = stream[i + 1][0] if i + 1 < L else x
            d = F.normalize(nxt.mean(-2), dim=-1)
            total = (nxt.mean(-2) * d).sum(-1).clamp_min(1e-30)
            acc[i]["attn_writes"].append(float(((ao.mean(-2) * d).sum(-1) / total).mean()))
            acc[i]["mlp_writes"].append(float(((mo.mean(-2) * d).sum(-1) / total).mean()))
    layers = [{k: round(float(np.mean(v)), 4) for k, v in a.items()} for a in acc]
    return {"checkpoint": str(checkpoint), "attention": cfg["model"]["attention_type"], "seed": cfg["seed"],
            "update": state["update"], "windows": len(locations), "layers": layers}


def table(results):
    lines = []
    for r in results:
        lines += [f"\n### {r['attention']} (seed {r['seed']}, update {r['update']}, {r['windows']} windows)\n",
                  "| metric | " + " | ".join(f"L{i + 1}" for i in range(len(r["layers"]))) + " |",
                  "|---|" + "---|" * len(r["layers"])]
        for k in KEYS:
            lines.append(f"| {k} | " + " | ".join(f"{l[k]:.3f}" for l in r["layers"]) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True); p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--output", required=True); p.add_argument("--windows", type=int, default=32)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    results = [analyse(c, a.data, a.windows, a.device) for c in a.checkpoints]
    Path(a.output).write_text(json.dumps(results, indent=2) + "\n")
    md = table(results)
    Path(a.output).with_suffix(".md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
