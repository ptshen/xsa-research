import json, math, torch
from xsa.data import TokenData
from xsa.evaluate import load_model
torch.set_num_threads(4)
out = {}
for tag in ('sanull', 'xsanull'):
    for s in (17, 29):
        model, st = load_model(f'runs/discard-{tag}-s{s}/checkpoint.pt', 'cpu'); model.float().eval()
        cfg = st['config']; d = TokenData('data/pilot-v2', 'val', cfg['model']['seq_len'])
        locs = d.fixed_windows(cfg['train']['eval_windows'], cfg['eval_seed'])[:16]
        L, H = model.cfg.n_layers, model.cfg.n_heads
        acc = torch.zeros(L, H, dtype=torch.float64); n = 0
        def sink(i):
            def f(q, k, v, y, z):
                t = q.size(-2)
                sc = (q.double() @ k.double().transpose(-1, -2)) / math.sqrt(q.size(-1))
                sc = sc.masked_fill(~torch.ones(t, t, dtype=torch.bool).tril(), -float('inf'))
                lse = torch.logsumexp(sc, -1)                      # log sum_j exp(s_ij)
                null = torch.sigmoid(-lse)                         # 1 / (1 + sum exp)
                acc[i] += null[0, :, 16:].mean(-1)
            return f
        for i, b in enumerate(model.blocks): b.attn.diagnostic_sink = sink(i)
        with torch.no_grad():
            for loc in locs:
                x, _ = d.batch([loc]); model(x)
        m = (acc / len(locs))
        out[f'{tag}-s{s}'] = m.tolist()
        print(tag, s, 'mean %.4f' % m.mean(), 'max head %.3f' % m.max(), 'heads>0.1:', int((m > .1).sum()), 'heads>0.5:', int((m > .5).sum()),
              'per-layer', ' '.join('%.3f' % x for x in m.mean(1)), flush=True)
json.dump(out, open('evidence/discard/post_hoc/null_slot_mass.json', 'w'))
