"""Small local (CPU / Apple MPS) screen of attention variants, for fast signal while GPU queues are slow.

Screening only: a tiny model on a few million tokens. Use it to rank variants and decide what to send
to the cluster, not as a result to report.

  # 1) tokenize text into the repo's packed format (jsonl with a "text" field, or .txt split on blank lines)
  python scripts/local_pilot.py prepare --text corpus.jsonl --output data/local --max-tokens 6000000
  # 2) train every variant from one shared initialization per seed, then summarize
  python scripts/local_pilot.py run --data data/local --output runs/local --device mps \
      --variants sa xsa sa_maskself sa_maskself_null sa_zeroself xsa_maskself_null --seeds 17 29
  python scripts/local_pilot.py summarize --output runs/local
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xsa.config import load_config  # noqa: E402
from xsa.data import TokenData, prepare_documents  # noqa: E402
from xsa.initialize import create_initial_state  # noqa: E402
from xsa.model import SELF_EXCLUSION_MODES, rope  # noqa: E402
from xsa.train import Trainer  # noqa: E402

DEFAULT_VARIANTS = ("sa", "xsa", "sa_maskself", "sa_maskself_null", "sa_zeroself", "xsa_maskself_null")


def documents(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open() as f:
            for i, line in enumerate(f):
                doc = json.loads(line)
                yield {"id": str(doc.get("id", i)), "text": doc["text"]}
    else:
        for i, text in enumerate(t for t in path.read_text().split("\n\n") if t.strip()):
            yield {"id": str(i), "text": text}


def prepare(args):
    m = prepare_documents(documents(args.text), args.output, source={"kind": "local_text", "path": Path(args.text).name},
                          val_fraction=args.val_fraction, max_tokens=args.max_tokens)
    print(json.dumps({s: {k: v for k, v in i.items() if k != "shards"} for s, i in m["splits"].items()}, indent=2))


def variant_config(base, variant, seed, init_path, from_layer=None):
    cfg = copy.deepcopy(base)
    cfg["model"]["attention_type"] = variant
    if from_layer is not None and variant in SELF_EXCLUSION_MODES:
        cfg["model"]["exclusion_from_layer"] = from_layer
    cfg.update(seed=seed, data_seed=seed + 1000, eval_seed=2017, initial_state_path=str(init_path))
    return cfg


@torch.no_grad()
def layer_diagnostics(model, data, locations, device):
    """Per layer, over the eval windows (positions >= 1, mean over heads and tokens):
    cos(y, v) of the attention aggregate, cos(z, v) of the head output, the self term
    a_ii*||v||/||y|| and the context term (y - a_ii v).u/||y|| (a_ii = 0 when the diagonal is masked)."""
    sums = [dict(cos_y=0., cos_z=0., self=0., context=0., diag=0.) for _ in model.blocks]
    count = 0

    def sink_for(layer, attn):
        def sink(q, k, v, y, z):
            mode = attn.exclusion
            if mode in ("mask", "mask_null"):
                a_ii = torch.zeros(v.shape[:-1], device=v.device)
            else:  # standard or zero-self softmax over j <= i (null-slot types would differ; none here)
                t = q.size(-2)
                s = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
                s = s.masked_fill(~torch.ones(t, t, dtype=torch.bool, device=q.device).tril(), -float("inf"))
                a_ii = s.softmax(-1).diagonal(dim1=-2, dim2=-1)
            u = F.normalize(v, dim=-1)
            yn = y.norm(dim=-1).clamp_min(1e-12)
            self_part = 0 if mode == "zero" or mode in ("mask", "mask_null") else a_ii * v.norm(dim=-1)
            ctx = (y * u).sum(-1) - self_part
            vals = dict(cos_y=F.cosine_similarity(y, v, dim=-1), cos_z=F.cosine_similarity(z, v, dim=-1),
                        self=(self_part / yn) if torch.is_tensor(self_part) else torch.zeros_like(yn),
                        context=ctx / yn, diag=a_ii)
            for key, val in vals.items():
                sums[layer][key] += float(val[..., 1:].mean())
        return sink

    for i, block in enumerate(model.blocks):
        block.attn.diagnostic_sink = sink_for(i, block.attn)
    try:
        for loc in locations:
            x, _ = data.batch([loc])
            model(x.to(device)); count += 1
    finally:
        for block in model.blocks:
            block.attn.diagnostic_sink = None
    return [{k: round(v / count, 4) for k, v in layer.items()} for layer in sums]


def init(args):
    """Create the shared per-seed initializations once, before parallel jobs start."""
    base = load_config(args.config)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = out / f"init-s{seed}.pt"
        if not path.exists():
            c = copy.deepcopy(base); c["seed"] = seed
            create_initial_state(c, path)
        print(path)


def run(args):
    base = load_config(args.config)
    if args.updates:
        base["train"]["updates"] = args.updates
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    init(args)
    for seed in args.seeds:
        init_path = out / f"init-s{seed}.pt"
        for variant in args.variants:
            run_dir = out / f"s{seed}" / variant
            if (run_dir / "result.json").exists():
                print(f"skip {variant} seed {seed}: done", flush=True); continue
            cfg = variant_config(base, variant, seed, init_path, args.exclusion_from_layer)
            start = time.monotonic()
            trainer = Trainer(cfg, args.data, run_dir, args.device, resume=(run_dir / "checkpoint.pt").exists())
            final = trainer.run()
            diag = layer_diagnostics(trainer.model.eval(), trainer.validation, trainer.eval_locations[:args.diag_windows],
                                     trainer.device)
            result = {"variant": variant, "seed": seed, "cross_entropy": final["cross_entropy"],
                      "window_losses": final["window_losses"], "seconds": time.monotonic() - start,
                      "tokens": trainer.tokens_seen, "layers": diag, "config": cfg}
            (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            for p in run_dir.glob("checkpoint*.pt"):
                if args.delete_checkpoints and p.name != "checkpoint.pt": p.unlink()
            print(f"{variant:>20} seed {seed}: CE {final['cross_entropy']:.4f}  ({result['seconds']:.0f}s)", flush=True)
    if not args.no_summary:
        summarize(args)


def paired_ci(a, b, reps=2000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
    boots = d[idx].mean(1)
    return float(d.mean()), float(np.quantile(boots, .025)), float(np.quantile(boots, .975))


def summarize(args):
    out = Path(args.output)
    results = [json.loads(p.read_text()) for p in sorted(out.glob("s*/*/result.json"))]
    if not results:
        print("no results yet"); return
    by = {}
    for r in results:
        by.setdefault(r["variant"], {})[r["seed"]] = r
    lines = ["| variant | seeds | CE (mean) | vs SA (95% CI, paired windows) | vs XSA (95% CI) |", "|---|---|---|---|---|"]
    summary = {}
    for variant, seeds in by.items():
        ce = float(np.mean([r["cross_entropy"] for r in seeds.values()]))
        row = {"seeds": sorted(seeds), "cross_entropy": ce}
        cells = []
        for ref in ("sa", "xsa"):
            common = [s for s in seeds if s in by.get(ref, {})]
            if variant == ref or not common:
                cells.append("—"); continue
            a = np.concatenate([seeds[s]["window_losses"] for s in common])
            b = np.concatenate([by[ref][s]["window_losses"] for s in common])
            m, lo, hi = paired_ci(a, b)
            row[f"minus_{ref}"] = [m, lo, hi]
            cells.append(f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        summary[variant] = row
        lines.append(f"| {variant} | {len(seeds)} | {ce:.4f} | {cells[0]} | {cells[1]} |")
    lines += ["", "Per-layer diagnostics, first seed (cos(y,v) / context term / self term / a_ii):", ""]
    n_layers = len(results[0]["layers"])
    lines.append("| variant | " + " | ".join(f"L{i + 1}" for i in range(n_layers)) + " |")
    lines.append("|---|" + "---|" * n_layers)
    for variant, seeds in by.items():
        layers = seeds[min(seeds)]["layers"]
        lines.append(f"| {variant} | " + " | ".join(
            f"{l['cos_y']:.2f} / {l['context']:.2f} / {l['self']:.2f} / {l['diag']:.2f}" for l in layers) + " |")
    text = "\n".join(lines)
    (out / "summary.md").write_text(text + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare"); a.add_argument("--text", required=True); a.add_argument("--output", required=True)
    a.add_argument("--max-tokens", type=int); a.add_argument("--val-fraction", type=float, default=.01)
    r = sub.add_parser("run"); r.add_argument("--data", required=True); r.add_argument("--output", required=True)
    r.add_argument("--config", default="configs/local_pilot.json"); r.add_argument("--device", default="cpu")
    r.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS)); r.add_argument("--seeds", nargs="+", type=int, default=[17])
    r.add_argument("--updates", type=int); r.add_argument("--exclusion-from-layer", type=int)
    r.add_argument("--diag-windows", type=int, default=16); r.add_argument("--delete-checkpoints", action="store_true", help="delete checkpoint.previous.pt (checkpoint.pt is always kept)")
    r.add_argument("--no-summary", action="store_true")
    i = sub.add_parser("init"); i.add_argument("--output", required=True)
    i.add_argument("--config", default="configs/local_pilot.json"); i.add_argument("--seeds", nargs="+", type=int, default=[17])
    s = sub.add_parser("summarize"); s.add_argument("--output", required=True)
    args = p.parse_args()
    {"prepare": prepare, "init": init, "run": run, "summarize": summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
