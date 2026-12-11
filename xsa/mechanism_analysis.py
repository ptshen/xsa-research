"""Experiment 2: per-layer/head/position geometry of trained checkpoints.

No training. Runs an fp32 forward on the fixed validation windows, with an
explicit attention reference (identical RoPE/scale/mask) only to obtain
attention weights; the reconstructed aggregate is checked against the model's
SDPA aggregate. All quantities use each checkpoint's own trained weights, so
cross-model differences reflect learned representations, not operator effects.

Per token i of a head (u_i = v_i/||v_i||, a_ij causal softmax weights):
  c_total   = u_i . y_i
  c_self    = a_ii ||v_i||
  c_context = sum_{j<i} a_ij u_i . v_j   (c_total = c_self + c_context)
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import TokenData, checksum
from .evaluate import load_model
from .model import operator_metadata

BUCKETS = [(0, 0), (1, 15), (16, 63), (64, 127), (128, 255), (256, 511)]
QUANTILES = (.05, .25, .5, .75, .95)
NEAR_ZERO = 1e-6
HIST_BINS = np.linspace(-1, 1, 81)


def summarize(values):
    """Count/mean/quantiles over finite entries; NaN marks an excluded token."""
    values = np.asarray(values, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    out = {'count': int(finite.size), 'excluded': int(values.size - finite.size)}
    if finite.size:
        out['mean'] = float(finite.mean())
        out.update({f'q{int(q*100):02d}': float(np.quantile(finite, q)) for q in QUANTILES})
    return out


def token_quantities(x, q, k, v, y, z, w_o, eps=1e-12, tau=None, gate=False):
    """Per-token tensors [batch, heads, time] for one layer (all fp32)."""
    t, d = v.size(-2), v.size(-1)
    mask = torch.ones(t, t, dtype=torch.bool).tril()
    weights = ((q @ k.transpose(-1, -2)) / math.sqrt(d)).masked_fill(~mask, -float('inf')).softmax(-1)
    y_ref = weights @ v
    reconstruction = (y_ref - y).norm(dim=-1).max() / y.norm(dim=-1).max().clamp_min(eps)
    u = F.normalize(v, dim=-1, eps=eps)
    v_norm, y_norm, z_norm = v.norm(dim=-1), y.norm(dim=-1), z.norm(dim=-1)
    c_total = (y * u).sum(-1)
    diag = weights.diagonal(dim1=-2, dim2=-1)
    c_self = diag * v_norm
    off = weights.masked_fill(torch.eye(t, dtype=torch.bool), 0.)
    c_context = ((off @ v) * u).sum(-1)
    r_norm = (y - c_total.unsqueeze(-1) * u).norm(dim=-1)
    valid_y = (y_norm > NEAR_ZERO) & (v_norm > NEAR_ZERO)
    valid_z = (z_norm > NEAR_ZERO) & (v_norm > NEAR_ZERO)
    nan = torch.tensor(float('nan'))
    raw_cos = torch.where(valid_y, c_total / y_norm.clamp_min(eps), nan)
    out = {
        'raw_cos': raw_cos, 'abs_raw_cos': raw_cos.abs(),
        'negative_alignment': torch.where(valid_y, (c_total < 0).float(), nan),
        'corrected_cos': torch.where(valid_z, F.cosine_similarity(z, v, dim=-1, eps=eps), nan),
        'y_norm': y_norm, 'r_norm': r_norm, 'z_norm': z_norm,
        'retention_r_over_y': torch.where(valid_y, r_norm / y_norm.clamp_min(eps), nan),
        'z_over_y': torch.where(y_norm > NEAR_ZERO, z_norm / y_norm.clamp_min(eps), nan),
        'diagonal_mass': diag,
        'c_self_over_y': torch.where(valid_y, c_self / y_norm.clamp_min(eps), nan),
        'c_context_over_y': torch.where(valid_y, c_context / y_norm.clamp_min(eps), nan),
        'context_opposes_self': torch.where(valid_y & (c_self > 0) & (c_context != 0),
                                            (c_context < 0).float(), nan),
        'context_dominates': torch.where(valid_y, (c_context.abs() > c_self.abs()).float(), nan),
    }
    decomposition = (c_self + c_context - c_total).abs().max() / c_total.abs().max().clamp_min(eps)
    # Residual-stream level: actual update o = W_O concat(heads), raw = same weights on y.
    b, h = v.size(0), v.size(1)
    concat = lambda a: a.transpose(1, 2).reshape(b, t, h * d)
    o, o_raw = concat(z) @ w_o.T, concat(y) @ w_o.T
    x_norm = x.norm(dim=-1).clamp_min(eps)
    residual = {'update_over_residual': o.norm(dim=-1) / x_norm,
                'raw_update_over_residual': o_raw.norm(dim=-1) / x_norm,
                'update_residual_cos': F.cosine_similarity(o, x, dim=-1, eps=eps),
                'raw_update_residual_cos': F.cosine_similarity(o_raw, x, dim=-1, eps=eps)}
    if tau is not None:
        b_cap = tau / math.sqrt(1 - tau * tau) * r_norm
        active = c_total.abs() > b_cap
        # beta = 1 - b/|c| when active, 0 otherwise; undefined (NaN) for c == 0.
        beta = torch.where(active, 1 - b_cap / c_total.abs().clamp_min(eps), torch.zeros_like(c_total))
        out['cap_active'] = active.float()
        out['effective_beta'] = torch.where(c_total != 0, beta, nan)
        # Self-component magnitude before and removed by the cap (all tokens, no exclusions):
        # sum(removed) / sum(abs) is the fixed beta removing the same total |c| on these activations.
        out['abs_self_component'] = c_total.abs()
        out['removed_self_component'] = beta * c_total.abs()
    elif gate:
        # Inverse gate: read the kept coefficient c' = z.u off the operator's own output, so
        # removed = |c| - |c'| = beta |c| (beta in [0, 1] keeps the sign of c).
        kept = (z * u).sum(-1)
        out['effective_beta'] = torch.where(c_total != 0, 1 - kept / torch.where(c_total != 0, c_total, 1.), nan)
        out['abs_self_component'] = c_total.abs()
        out['removed_self_component'] = (c_total.abs() - kept.abs()).clamp_min(0)
    return out, residual, {'reconstruction_rel_error': float(reconstruction),
                           'decomposition_rel_error': float(decomposition)}


@torch.no_grad()
def analyze(checkpoint, data, windows=64, batch=8):
    model, state = load_model(checkpoint, 'cpu')
    cfg = state['config']
    if model.cfg.attention_type == 'value_penalty':
        raise ValueError('B changes attention weights; this decomposition uses ordinary softmax weights')
    if cfg['data_kind'] == 'fixture' and windows > 64:
        raise ValueError('fixture analysis is bounded')
    tokens = TokenData(data, 'val', cfg['model']['seq_len'])
    locations = tokens.fixed_windows(windows, cfg['eval_seed'])
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    head_values = [[{} for _ in range(n_heads)] for _ in range(n_layers)]
    layer_values = [{} for _ in range(n_layers)]
    checks = []
    captured = {}
    for i, block in enumerate(model.blocks):
        block.register_forward_pre_hook(lambda m, a, i=i: captured.__setitem__(('x', i), a[0].detach()))
        block.attn.diagnostic_sink = lambda q, k, v, y, z, i=i: captured.__setitem__(('attn', i), (q, k, v, y, z))
    tau = model.cfg.alignment_tau
    gate = model.cfg.attention_type == 'inverse_gate'
    for start in range(0, len(locations), batch):
        x, _ = tokens.batch(locations[start:start + batch])
        captured.clear(); model(x)
        for i, block in enumerate(model.blocks):
            q, k, v, y, z = [a.float() for a in captured[('attn', i)]]
            per_token, residual, check = token_quantities(captured[('x', i)].float(), q, k, v, y, z,
                                                          block.attn.c_proj.weight.float(), model.cfg.projection_eps, tau, gate)
            checks.append(check)
            for name, value in per_token.items():
                for h in range(n_heads):
                    head_values[i][h].setdefault(name, []).append(value[:, h].numpy())
            for name, value in residual.items():
                layer_values[i].setdefault(name, []).append(value.numpy())
    layers = []
    for i in range(n_layers):
        heads = []
        for h in range(n_heads):
            arrays = {name: np.concatenate(parts) for name, parts in head_values[i][h].items()}
            heads.append({'all': {name: summarize(a) for name, a in arrays.items()},
                          'by_position': {f'{lo}-{hi}': {name: summarize(a[:, lo:hi + 1]) for name, a in arrays.items()}
                                          for lo, hi in BUCKETS},
                          'raw_cos_histogram': np.histogram(arrays['raw_cos'][np.isfinite(arrays['raw_cos'])],
                                                            HIST_BINS)[0].tolist()})
        residual = {name: np.concatenate(parts) for name, parts in layer_values[i].items()}
        layers.append({'heads': heads, 'residual': {name: summarize(a) for name, a in residual.items()}})
    worst = {key: max(c[key] for c in checks) for key in checks[0]}
    if worst['reconstruction_rel_error'] > 1e-4 or worst['decomposition_rel_error'] > 1e-4:
        raise ValueError(f'explicit reference disagrees with model aggregate: {worst}')
    return {**operator_metadata(model.cfg), 'checkpoint': str(checkpoint),
            'checkpoint_sha256': checksum(checkpoint), 'checkpoint_tokens': state['tokens_seen'],
            'scientific_result': cfg['data_kind'] != 'fixture', 'split': 'val', 'windows': len(locations),
            'eval_seed': cfg['eval_seed'], 'tokens_per_head': len(locations) * cfg['model']['seq_len'],
            'numerical_checks': worst, 'position_buckets': BUCKETS, 'near_zero_cutoff': NEAR_ZERO,
            'histogram_bins': HIST_BINS.tolist(), 'layers': layers,
            'conventions': ('fp32 forward on the fixed evaluation windows. Cosines/ratios exclude tokens with '
                            '||y|| or ||v|| <= 1e-6 (counted as excluded). x is the pre-attention-add residual '
                            '(block input), not the LayerNorm output; o = W_O concat(z), no bias (bias=False). '
                            'raw_* applies W_O to the uncorrected aggregate at identical weights. '
                            'context_opposes_self is over tokens with c_self > 0. Quantiles pool all '
                            'tokens of a head/bucket; windows share documents, so counts overstate independence.')}


def plot(results, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    label = lambda r: r['attention'] + (f" τ={r['alignment_tau']}" if r['alignment_tau'] is not None else '') + \
        (f" γ={r['gate_gamma']}" if r.get('gate_gamma') is not None else '') + \
        (f" β={r['removal_beta']}" if r.get('removal_beta') is not None else '')
    grid = lambda r, key: np.array([[h['all'][key].get('mean', np.nan) for h in layer['heads']] for layer in r['layers']])
    for key, title, cmap, limits in [('raw_cos', 'Mean raw cos(y, v)', 'RdBu_r', (-1, 1)),
                                     ('retention_r_over_y', 'Mean norm retention ||r||/||y||', 'viridis', (0, 1)),
                                     ('diagonal_mass', 'Mean diagonal attention mass', 'viridis', (0, 1))]:
        fig, axes = plt.subplots(1, len(results), figsize=(3.6 * len(results), 3.4), constrained_layout=True, squeeze=False)
        for ax, r in zip(axes[0], results):
            image = ax.imshow(grid(r, key), cmap=cmap, vmin=limits[0], vmax=limits[1])
            ax.set(title=label(r), xlabel='head', ylabel='layer')
        fig.colorbar(image, ax=axes[0].tolist(), shrink=.8)
        fig.suptitle(f'{title}; {results[0]["windows"]} validation windows × 512 tokens per head, fp32; trained weights per model')
        fig.savefig(outdir / f'heatmap_{key}.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, len(results), figsize=(3.8 * len(results), 3.4), constrained_layout=True, squeeze=False, sharey=True)
    for ax, r in zip(axes[0], results):
        layers = np.arange(1, len(r['layers']) + 1)
        for key, name in [('c_self_over_y', 'self: a_ii||v_i||/||y||'), ('c_context_over_y', 'context: Σ_j<i a_ij u·v_j/||y||')]:
            ax.plot(layers, grid(r, key).mean(1), marker='o', label=name)
        ax.axhline(0, color='k', lw=.5); ax.set(title=label(r), xlabel='layer', ylabel='mean signed contribution (head mean)')
    axes[0][0].legend(fontsize=8)
    fig.savefig(outdir / 'alignment_sources.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, results[0]['layers'].__len__(), figsize=(18, 3), constrained_layout=True, sharey=True, squeeze=False)
    axes = axes[0]
    centers = (HIST_BINS[1:] + HIST_BINS[:-1]) / 2
    for i, ax in enumerate(axes):
        for r in results:
            counts = np.sum([h['raw_cos_histogram'] for h in r['layers'][i]['heads']], axis=0)
            ax.plot(centers, counts / max(counts.sum(), 1), label=label(r))
        ax.set(title=f'layer {i + 1}', xlabel='raw cos(y, v)')
    axes[0].set_ylabel('fraction of resolved tokens'); axes[0].legend(fontsize=8)
    fig.savefig(outdir / 'raw_cos_distributions.png', dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='action', required=True)
    a = sub.add_parser('analyze'); a.add_argument('--checkpoint', required=True); a.add_argument('--data', required=True)
    a.add_argument('--output', required=True); a.add_argument('--windows', type=int, default=64)
    b = sub.add_parser('plot'); b.add_argument('--inputs', nargs='+', required=True); b.add_argument('--outdir', required=True)
    args = p.parse_args()
    torch.set_num_threads(int(__import__('os').environ.get('SLURM_CPUS_PER_TASK', '1')))
    if args.action == 'analyze':
        result = analyze(args.checkpoint, args.data, args.windows)
        Path(args.output).write_text(json.dumps(result, indent=1, allow_nan=False) + '\n')
    else:
        plot([json.loads(Path(f).read_text()) for f in args.inputs], args.outdir)


if __name__ == '__main__':
    main()
