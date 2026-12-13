"""nanoGPT-derived pre-norm GPT; see references/nanogpt_LICENSE."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

RESCALED_TYPES = ("norm_matched_sa", "norm_restored_xsa")
ATTENTION_TYPES = ("sa", "xsa", "alignment_cap", "value_penalty", "output_geometry") + RESCALED_TYPES + ("partial_xsa", "inverse_gate") + \
    ("sa_null", "xsa_null", "xsa_prev") + \
    ("sa_maskself", "sa_maskself_null", "sa_zeroself", "xsa_maskself_null") + \
    ("sa_mean", "xsa_mean", "sa_hbias", "xsa_hbias", "xsa_mean_hbias")
# Discard-channel stage: softmax-off-by-one ("null" attention: a zero logit with a zero value,
# so a head can put weight on nothing) and projection off the previous token's value.
NULL_TYPES = ("sa_null", "xsa_null")
# Self-exclusion stage: keep the token's own value out of the aggregate *inside* attention
# instead of projecting it out afterwards. Mode names are passed to exclude_self_attention.
#   sa_maskself       diagonal logit masked, mass renormalized over j < i (position 0 keeps self)
#   sa_maskself_null  diagonal masked plus a zero key/value null slot (position 0 -> 0)
#   sa_zeroself       a_ii stays in the softmax but carries a zero value (position 0 -> 0)
#   xsa_maskself_null sa_maskself_null followed by XSA's projection off v_i
# Shared-direction stage: besides v_i, remove the causal running mean of the head's values
# m_i = mean_{j<=i} v_j (the common value direction that grows with depth), and/or give each
# head an explicit learned output bias, so a constant need not be smuggled through values.
#   sa_mean        y minus its projection on m_i
#   xsa_mean       y minus its projection on span{v_i, m_i}
#   sa_hbias       SA plus a learned per-head output bias (zero init, no weight decay)
#   xsa_hbias      XSA plus the bias
#   xsa_mean_hbias xsa_mean plus the bias
HBIAS_TYPES = ("sa_hbias", "xsa_hbias", "xsa_mean_hbias")
SELF_EXCLUSION_MODES = {"sa_maskself": "mask", "sa_maskself_null": "mask_null",
                        "sa_zeroself": "zero", "xsa_maskself_null": "mask_null"}
# Frozen before any grid run: floor on perpendicular strength s before s**gamma, bounding
# d(s**gamma)/ds = gamma * s**(gamma - 1) near collinear outputs (<= 250 at gamma = 0.25).
GATE_S_MIN = 1e-4
# Frozen before any mechanism run: largest factor by which norm restoration
# may amplify the XSA output. Active when |cos(y, v)| > sqrt(1 - 1/cap^2).
NORM_RESTORE_CAP = 10.0


@dataclass
class ModelConfig:
    vocab_size: int = 50304
    n_layers: int = 6
    d_model: int = 384
    n_heads: int = 6
    head_dim: int = 64
    seq_len: int = 512
    attention_type: str = "sa"
    dropout: float = 0.0
    bias: bool = False
    rope_base: float = 10000.0
    projection_eps: float = 1e-12
    projection_precision: str = "float32"
    backend: str = "sdpa"
    alignment_tau: float | None = None
    similarity_lambda: float | None = None
    query_chunk_size: int | None = None
    removal_beta: float | None = None
    gate_gamma: float | None = None
    # Self-exclusion types only: apply the exclusion in layers with index >= this value
    # (0-based); earlier layers run plain SA (sa_*) or plain XSA (xsa_*). None = all layers.
    exclusion_from_layer: int | None = None

    def __post_init__(self):
        if self.attention_type not in ATTENTION_TYPES:
            raise ValueError("unknown attention_type")
        if self.attention_type in RESCALED_TYPES and self.projection_precision != "float32":
            raise ValueError("norm-calibrated controls require float32 reductions")
        if self.attention_type == "alignment_cap":
            if self.alignment_tau is None or not 0 <= self.alignment_tau < 1:
                raise ValueError("alignment_tau must satisfy 0 <= tau < 1")
            if self.projection_precision != "float32":
                raise ValueError("alignment_cap requires float32 projection reductions")
        elif self.alignment_tau is not None:
            raise ValueError("alignment_tau is only valid for alignment_cap")
        if self.attention_type == "partial_xsa":
            if (isinstance(self.removal_beta, bool) or not isinstance(self.removal_beta, (int, float))
                    or not 0 <= self.removal_beta <= 1):
                raise ValueError("removal_beta must satisfy 0 <= beta <= 1")
            if self.projection_precision != "float32":
                raise ValueError("partial_xsa requires float32 projection reductions")
        elif self.removal_beta is not None:
            raise ValueError("removal_beta is only valid for partial_xsa")
        if self.attention_type == "inverse_gate":
            if (isinstance(self.gate_gamma, bool) or not isinstance(self.gate_gamma, (int, float))
                    or not math.isfinite(self.gate_gamma) or self.gate_gamma <= 0):
                raise ValueError("gate_gamma must be finite and positive")
            if self.projection_precision != "float32":
                raise ValueError("inverse_gate requires float32 projection reductions")
        elif self.gate_gamma is not None:
            raise ValueError("gate_gamma is only valid for inverse_gate")
        if self.attention_type == "value_penalty":
            if self.similarity_lambda is None or not math.isfinite(self.similarity_lambda) or self.similarity_lambda < 0:
                raise ValueError("similarity_lambda must be finite and nonnegative")
            if self.query_chunk_size is not None and (type(self.query_chunk_size) is not int or self.query_chunk_size < 1):
                raise ValueError("query_chunk_size must be a positive integer")
        elif self.similarity_lambda is not None or self.query_chunk_size is not None:
            raise ValueError("similarity_lambda and query_chunk_size are only valid for value_penalty")
        if self.attention_type in SELF_EXCLUSION_MODES:
            if self.exclusion_from_layer is not None and (type(self.exclusion_from_layer) is not int
                                                          or not 0 <= self.exclusion_from_layer < self.n_layers):
                raise ValueError("exclusion_from_layer must be an int in [0, n_layers)")
        elif self.exclusion_from_layer is not None:
            raise ValueError("exclusion_from_layer is only valid for self-exclusion types")
        if self.attention_type in ("xsa_null", "xsa_prev", "xsa_maskself_null", "sa_mean", "xsa_mean", "xsa_hbias",
                                   "xsa_mean_hbias") and self.projection_precision != "float32":
            raise ValueError("projection variants require float32 reductions")
        if self.attention_type in ("value_penalty", "output_geometry") and self.projection_precision != "float32":
            raise ValueError("B/C require float32 reductions")
        if self.head_dim % 2 or min(self.head_dim, self.n_heads, self.d_model, self.n_layers, self.seq_len) <= 0:
            raise ValueError("positive dimensions and even head_dim required")
        if self.projection_precision not in ("float32", "native") or not math.isfinite(self.projection_eps) or self.projection_eps <= 0:
            raise ValueError("invalid projection precision/epsilon")
        if self.backend not in ("sdpa", "reference"):
            raise ValueError("unknown attention backend")


def project(y, v, eps=1e-12, precision="float32"):
    """Project each aggregate off its own value; preserve float64 references."""
    dtype = y.dtype
    if precision == "float32" and dtype in (torch.float16, torch.bfloat16):
        y, v = y.float(), v.float()
    v_hat = F.normalize(v, dim=-1, eps=eps)
    return (y - (y * v_hat).sum(dim=-1, keepdim=True) * v_hat).to(dtype)


def cap_alignment(y, v, tau, eps=1e-12):
    """Direction A; cosine bound applies when ||v|| >= eps and output is nonzero.

    Match XSA's clamped normalization below eps, including its tau=0 limit.
    Zero v leaves y unchanged. Float64 is retained for numerical references.
    """
    if tau is None or not 0 <= tau < 1:
        raise ValueError("tau must satisfy 0 <= tau < 1")
    if tau == 0:
        return project(y, v, eps, "float32")
    dtype = y.dtype
    if dtype in (torch.float16, torch.bfloat16):
        y, v = y.float(), v.float()
    u = F.normalize(v, dim=-1, eps=eps)
    c = (y * u).sum(dim=-1, keepdim=True)
    r = y - c * u
    b = (tau / math.sqrt(1 - tau * tau)) * r.norm(dim=-1, keepdim=True)
    return (r + c.clamp(min=-b, max=b) * u).to(dtype)


def partial_project(y, v, beta, eps=1e-12):
    """Fixed partial removal: y - beta * (y.u) u, the same beta for every token.

    beta=1 is XSA's projection and beta=0 returns y, both exactly. Uses XSA's
    clamped normalization (zero v leaves y unchanged); fp32 reductions under
    bf16/fp16, float64 preserved for references.
    """
    if not 0 <= beta <= 1:
        raise ValueError("beta must satisfy 0 <= beta <= 1")
    if beta == 1:
        return project(y, v, eps, "float32")
    if beta == 0:
        return y
    dtype = y.dtype
    if dtype in (torch.float16, torch.bfloat16):
        y, v = y.float(), v.float()
    u = F.normalize(v, dim=-1, eps=eps)
    return (y - beta * (y * u).sum(dim=-1, keepdim=True) * u).to(dtype)


def inverse_gate(y, v, gamma, eps=1e-12, s_min=GATE_S_MIN):
    """Inverse adaptive gate: y - s**gamma * (y.u) u, with s = ||r|| / ||y|| (= sin of the
    angle between y and v). Tokens with strong perpendicular content lose more of their
    self-component; strongly self-aligned tokens keep more. Position 0 (index 0 of the
    time axis, dim -2) follows XSA exactly: beta = 1 there (user decision 2026-12-08).

    Norms use rescale_terms' guarded sqrt(max(||.||^2, eps^2)); s is clamped to
    [s_min, 1] before the power. Gradients flow through s (no detach). Zero v leaves y
    unchanged (c = 0); zero y returns zero.
    """
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    dtype = y.dtype
    y, r, y_norm, r_norm = rescale_terms(y, v, eps)
    v = v.to(y.dtype)
    u = F.normalize(v, dim=-1, eps=eps)
    c = (y * u).sum(dim=-1, keepdim=True)
    beta = (r_norm / y_norm).clamp(min=s_min, max=1.0).pow(gamma)
    first = torch.zeros_like(beta, dtype=torch.bool)
    first[..., 0, :] = True
    beta = torch.where(first, torch.ones_like(beta), beta)
    return (y - beta * c * u).to(dtype)


def null_attention(q, k, v, dropout=0.0):
    """Causal softmax-off-by-one: sum_j exp(s_ij) v_j / (1 + sum_j exp(s_ij)).

    Implemented as SDPA over one extra key/value pair that is exactly zero, visible to every
    query: its score is q.0/sqrt(d) = 0 (weight e^0 = 1 in the denominator) and its value is 0.
    """
    b, h, t, d = q.shape
    zero = torch.zeros(b, h, 1, d, dtype=k.dtype, device=k.device)
    mask = torch.ones(t, t + 1, dtype=torch.bool, device=q.device).tril(1)
    return F.scaled_dot_product_attention(q, torch.cat((zero, k), -2), torch.cat((zero, v), -2),
                                          attn_mask=mask, dropout_p=dropout)


def exclude_self_attention(q, k, v, mode, dropout=0.0):
    """Causal attention whose aggregate never contains the query's own value v_i.

    mode="mask":      softmax over j < i only. Position 0 has no other key, so it keeps
                      attending to itself (y_0 = v_0, as in SA).
    mode="mask_null": softmax over j < i plus one zero key/value slot (score 0, value 0),
                      so a head can still put mass on "nothing". Position 0 outputs 0.
    mode="zero":      softmax over j <= i, but the diagonal term carries a zero value:
                      y_i = sum_{j<i} a_ij v_j with a_ii still in the denominator, i.e. a
                      learned, query-dependent sink at the token's own key. Position 0 -> 0.

    All modes run SDPA with an explicit boolean mask (no flash kernel). "zero" doubles the
    key axis ([K, K] with values [V, 0]) so the diagonal score is computed exactly once.
    """
    t = q.size(-2)
    idx = torch.arange(t, device=q.device)
    strict = idx[None, :] < idx[:, None]
    if mode == "mask":
        mask = strict.clone()
        mask[0, 0] = True
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)
    if mode == "mask_null":
        b, h, _, d = q.shape
        zero = torch.zeros(b, h, 1, d, dtype=k.dtype, device=k.device)
        mask = torch.cat((torch.ones(t, 1, dtype=torch.bool, device=q.device), strict), dim=-1)
        return F.scaled_dot_product_attention(q, torch.cat((zero, k), -2), torch.cat((zero, v), -2),
                                              attn_mask=mask, dropout_p=dropout)
    if mode == "zero":
        mask = torch.cat((strict, idx[None, :] == idx[:, None]), dim=-1)
        return F.scaled_dot_product_attention(q, torch.cat((k, k), -2), torch.cat((v, torch.zeros_like(v)), -2),
                                              attn_mask=mask, dropout_p=dropout)
    raise ValueError(mode)


def running_mean(v):
    """Causal running mean over the time axis (dim -2): m_i = mean_{j<=i} v_j."""
    n = torch.arange(1, v.size(-2) + 1, device=v.device, dtype=v.dtype)[:, None]
    return v.cumsum(-2) / n


def mean_project(y, v, keep_self, eps=1e-12):
    """Remove the causal running-mean value direction m_i, and v_i too unless keep_self.

    With v_i removed, the second direction is m_i orthogonalized against v_i (Gram-Schmidt);
    when that remainder is below eps (e.g. position 0, where m_0 = v_0) only v_i is removed,
    i.e. XSA. fp32 reductions under bf16/fp16; float64 preserved for references.
    """
    dtype = y.dtype
    if dtype in (torch.float16, torch.bfloat16):
        y, v = y.float(), v.float()
    m = running_mean(v)
    if keep_self:
        u = F.normalize(m, dim=-1, eps=eps)
        return (y - (y * u).sum(-1, keepdim=True) * u).to(dtype)
    u1 = F.normalize(v, dim=-1, eps=eps)
    w = m - (m * u1).sum(-1, keepdim=True) * u1
    w_norm = w.norm(dim=-1, keepdim=True)
    resolved = w_norm > eps * m.norm(dim=-1, keepdim=True).clamp_min(eps) * 1e4
    u2 = torch.where(resolved, w / w_norm.clamp_min(eps), torch.zeros_like(w))
    return (y - (y * u1).sum(-1, keepdim=True) * u1 - (y * u2).sum(-1, keepdim=True) * u2).to(dtype)


def prev_project(y, v, eps=1e-12):
    """Project each aggregate off the PREVIOUS token's value direction (position 0 uses its
    own, i.e. XSA there). Same clamped normalization and fp32 reductions as project()."""
    dtype = y.dtype
    if dtype in (torch.float16, torch.bfloat16):
        y, v = y.float(), v.float()
    u = F.normalize(v, dim=-1, eps=eps)
    u = torch.cat((u[..., :1, :], u[..., :-1, :]), dim=-2)
    return (y - (y * u).sum(dim=-1, keepdim=True) * u).to(dtype)


def rescale_terms(y, v, eps=1e-12):
    """XSA residual and guarded norms for the direction/magnitude controls.

    Uses XSA's clamped normalization of v, so zero v gives r = y. Norms are
    sqrt(max(||.||^2, eps^2)): finite forward and backward at zero vectors.
    Returns fp32 tensors for bf16/fp16 inputs; float64 is preserved.
    """
    if y.dtype in (torch.float16, torch.bfloat16):
        y, v = y.float(), v.float()
    u = F.normalize(v, dim=-1, eps=eps)
    r = y - (y * u).sum(dim=-1, keepdim=True) * u
    y_norm = y.square().sum(-1, keepdim=True).clamp_min(eps * eps).sqrt()
    r_norm = r.square().sum(-1, keepdim=True).clamp_min(eps * eps).sqrt()
    return y, r, y_norm, r_norm


def norm_matched_sa(y, v, eps=1e-12):
    """SA direction with XSA's per-token head-space norm: y * ||r|| / ||y||.

    The retention factor (= sqrt(1 - cos(y, v)^2) for resolved inputs) is
    differentiable; gradients reach v through it. Zero y returns zero.
    """
    dtype = y.dtype
    y, _, y_norm, r_norm = rescale_terms(y, v, eps)
    return (y * (torch.minimum(r_norm, y_norm) / y_norm)).to(dtype)


def norm_restored_xsa(y, v, eps=1e-12, cap=NORM_RESTORE_CAP):
    """XSA direction with SA's per-token norm: r * min(||y|| / ||r||, cap).

    Exact norm restoration holds only when ||r|| >= ||y|| / cap; otherwise the
    factor is capped (including collinear/first-position outputs, where r is
    zero up to roundoff and the result stays near zero). Fully differentiable.
    """
    dtype = y.dtype
    _, r, y_norm, r_norm = rescale_terms(y, v, eps)
    return (r * (y_norm / torch.maximum(r_norm, y_norm / cap))).to(dtype)


def correct_aggregate(y, v, kind, eps=1e-12, precision="float32", tau=None, beta=None, gamma=None):
    if kind == "inverse_gate":
        return inverse_gate(y, v, gamma, eps)
    if kind == "sa_mean":
        return mean_project(y, v, keep_self=True, eps=eps)
    if kind in ("xsa_mean", "xsa_mean_hbias"):
        return mean_project(y, v, keep_self=False, eps=eps)
    if kind == "sa_hbias":
        return y
    if kind in ("xsa_null", "xsa_maskself_null", "xsa_hbias"):
        return project(y, v, eps, precision)
    if kind in ("sa_maskself", "sa_maskself_null", "sa_zeroself"):
        return y
    if kind == "xsa_prev":
        return prev_project(y, v, eps)
    if kind == "sa_null":
        return y
    if kind == "partial_xsa":
        return partial_project(y, v, beta, eps)
    if kind == "xsa":
        return project(y, v, eps, precision)
    if kind == "alignment_cap":
        return cap_alignment(y, v, tau, eps)
    if kind == "norm_matched_sa":
        return norm_matched_sa(y, v, eps)
    if kind == "norm_restored_xsa":
        return norm_restored_xsa(y, v, eps)
    if kind != "sa":
        raise ValueError(kind)
    return y


def value_penalty_attention(q, k, v, strength, chunk_size=128, eps=1e-12, dropout=0.0):
    """B: explicit causal attention with a differentiable positive-cosine penalty.

    Query chunks bound each temporary matrix, not all tensors saved by autograd.
    Clamped normalization leaves zero values at zero; values below eps are damped.
    """
    if strength is None or not math.isfinite(strength) or strength < 0:
        raise ValueError("similarity_lambda must be finite and nonnegative")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    dtype = q.dtype
    with torch.autocast(device_type=q.device.type, enabled=False):
        if dtype in (torch.float16, torch.bfloat16):
            q, k, v = q.float(), k.float(), v.float()
        unit = F.normalize(v, dim=-1, eps=eps)
        keys = torch.arange(k.size(-2), device=q.device)
        chunks = []
        for start in range(0, q.size(-2), chunk_size):
            stop = min(start + chunk_size, q.size(-2))
            positive = (unit[..., start:stop, :] @ unit.transpose(-1, -2)).clamp_min(0)
            scores = (q[..., start:stop, :] @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
            causal = keys[None, :] <= torch.arange(start, stop, device=q.device)[:, None]
            weights = (scores - strength * positive).masked_fill(~causal, -float("inf")).softmax(-1)
            chunks.append(F.dropout(weights, dropout, training=dropout > 0) @ v)
        return torch.cat(chunks, dim=-2).to(dtype)


def geometry_terms(v, output_weight, eps=1e-12):
    """Gram product, quadratic denominator and conservative resolution threshold.

    The relative floor scales with dtype precision, dot-product dimensions,
    ||v||^2 and ||W_h||_F^2. It rejects near-null directions unresolved by Gram
    arithmetic rather than dividing by cancellation noise. No metric ridge.
    """
    w = output_weight.to(v.dtype).reshape(-1, v.size(1), v.size(-1)).permute(1, 0, 2)
    gram = w.transpose(-1, -2) @ w
    gv = v @ gram
    denominator = (v * gv).sum(-1, keepdim=True)
    roundoff = torch.finfo(v.dtype).eps * (w.size(-2) + 2 * w.size(-1))
    threshold = (roundoff * w.square().sum((-1, -2))[None, :, None, None]
                 * v.square().sum(-1, keepdim=True)).clamp_min(eps**2)
    return gv, denominator, threshold


def geometry_project(y, v, output_weight, eps=1e-12):
    """C: per-head projection under W_h.T @ W_h, with gradients through W_h.

    Linear.weight has shape [d_model, heads * head_dim]. Skip correction when
    the computed squared written-value norm is below the absolute/relative
    resolution threshold. No ridge or inverse is used; guard cases have no bound.
    """
    dtype = y.dtype
    with torch.autocast(device_type=y.device.type, enabled=False):
        if dtype in (torch.float16, torch.bfloat16):
            y, v = y.float(), v.float()
        gv, denominator, threshold = geometry_terms(v, output_weight, eps)
        numerator = (y * gv).sum(-1, keepdim=True)
        valid = denominator > threshold
        safe_denominator = torch.where(valid, denominator, 1.)
        scale = torch.where(valid, numerator / safe_denominator, 0.)
        return (y - scale * v).to(dtype)


def operator_metadata(cfg):
    """Effective operator settings, including the backend B actually executes."""
    if isinstance(cfg, dict):
        cfg = ModelConfig(**cfg)
    meta = {"attention": cfg.attention_type, "alignment_tau": cfg.alignment_tau,
            "similarity_lambda": cfg.similarity_lambda, "query_chunk_size": cfg.query_chunk_size,
            "attention_backend": "explicit fp32 query chunks" if cfg.attention_type == "value_penalty" else cfg.backend}
    if cfg.attention_type in RESCALED_TYPES:  # Older methods keep their exact record schema.
        meta["norm_restore_cap"] = NORM_RESTORE_CAP if cfg.attention_type == "norm_restored_xsa" else None
        meta["rescale_gradient"] = "differentiated (no detach)"
    if cfg.attention_type == "partial_xsa":
        meta["removal_beta"] = cfg.removal_beta
    if cfg.attention_type == "inverse_gate":
        meta["gate_gamma"] = cfg.gate_gamma
        meta["gate_s_min"] = GATE_S_MIN
        meta["gate_position0"] = "xsa"
    if cfg.attention_type in SELF_EXCLUSION_MODES:
        meta["self_exclusion_mode"] = SELF_EXCLUSION_MODES[cfg.attention_type]
        meta["exclusion_from_layer"] = cfg.exclusion_from_layer
        meta["attention_backend"] = "sdpa with explicit mask (excluded layers)"
    return meta


def rope(x, offset=0, base=10000.0):
    """Full-head RoPE using adjacent even/odd pairs, Q and K only."""
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv = base ** (-torch.arange(0, x.size(-1), 2, device=x.device, dtype=dtype) / x.size(-1))
    angle = torch.arange(offset, offset + x.size(-2), device=x.device, dtype=dtype)[:, None] * inv
    cos, sin = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


def attention(q, k, v, kind="sa", backend="sdpa", dropout=0.0, eps=1e-12, precision="float32", tau=None, beta=None, gamma=None):
    if backend == "sdpa":
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
    elif backend == "reference":
        mask = torch.ones(q.size(-2), k.size(-2), device=q.device, dtype=torch.bool).tril()
        weights = ((q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))).masked_fill(~mask, -float("inf")).softmax(-1)
        y = F.dropout(weights, dropout, training=dropout > 0) @ v
    else:
        raise ValueError(backend)
    return correct_aggregate(y, v, kind, eps, precision, tau, beta, gamma)


class Attention(nn.Module):
    def __init__(self, cfg, layer=0):
        super().__init__()
        self.cfg = cfg
        self.layer = layer
        if cfg.attention_type in HBIAS_TYPES:
            self.head_bias = nn.Parameter(torch.zeros(cfg.n_heads, 1, cfg.head_dim))
        self.width = cfg.n_heads * cfg.head_dim
        self.c_attn = nn.Linear(cfg.d_model, 3 * self.width, bias=cfg.bias)
        self.c_proj = nn.Linear(self.width, cfg.d_model, bias=cfg.bias)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.diagnostic_sink = None

    @property
    def exclusion(self):
        """Self-exclusion mode active in this layer, or None. Read from self.cfg on every
        call because probe harnesses swap block.attn.cfg on a live model."""
        mode = SELF_EXCLUSION_MODES.get(self.cfg.attention_type)
        start = self.cfg.exclusion_from_layer
        return None if mode is None or (start is not None and self.layer < start) else mode

    @property
    def correction(self):
        """Post-aggregate operator; self-exclusion types run their plain family below
        exclusion_from_layer."""
        kind = self.cfg.attention_type
        if kind in SELF_EXCLUSION_MODES and self.exclusion is None:
            return "xsa" if kind.startswith("xsa") else "sa"
        return kind

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = [a.view(b, t, self.cfg.n_heads, self.cfg.head_dim).transpose(1, 2)
                   for a in self.c_attn(x).split(self.width, dim=-1)]
        q, k = rope(q, base=self.cfg.rope_base), rope(k, base=self.cfg.rope_base)
        dropout = self.cfg.dropout if self.training else 0.0
        if self.cfg.attention_type == "value_penalty":
            z = value_penalty_attention(q, k, v, self.cfg.similarity_lambda,
                                        self.cfg.query_chunk_size or 128, self.cfg.projection_eps, dropout)
            # The ordinary aggregate is needed only for bounded diagnostics.
            y = attention(q, k, v, "sa", self.cfg.backend, dropout) if self.diagnostic_sink is not None else z
        else:
            if self.cfg.attention_type in NULL_TYPES:
                y = null_attention(q, k, v, dropout)
            elif self.exclusion:
                y = exclude_self_attention(q, k, v, self.exclusion, dropout)
            else:
                y = attention(q, k, v, "sa", self.cfg.backend, dropout)
            if self.cfg.attention_type == "output_geometry":
                z = geometry_project(y, v, self.c_proj.weight, self.cfg.projection_eps)
            else:
                z = correct_aggregate(y, v, self.correction, self.cfg.projection_eps,
                                      self.cfg.projection_precision, self.cfg.alignment_tau, self.cfg.removal_beta,
                                      self.cfg.gate_gamma)
        if hasattr(self, "head_bias"):
            z = z + self.head_bias.to(z.dtype)
        if self.diagnostic_sink is not None:
            self.diagnostic_sink(q.detach(), k.detach(), v.detach(), y.detach(), z.detach())
        return self.resid_dropout(self.c_proj(z.transpose(1, 2).contiguous().view(b, t, self.width)))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=cfg.bias)
        self.c_proj = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, cfg, layer=0):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.d_model, eps=1e-5, bias=cfg.bias)
        self.attn = Attention(cfg, layer)
        self.ln_2 = nn.LayerNorm(cfg.d_model, eps=1e-5, bias=cfg.bias)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.ln_emb = nn.LayerNorm(cfg.d_model, eps=1e-5, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model, eps=1e-5, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens):
        if tokens.size(1) > self.cfg.seq_len:
            raise ValueError("sequence exceeds configured context")
        x = self.drop(self.ln_emb(self.wte(tokens)))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        embedding = self.wte.weight.numel()
        return {"total_unique": total, "token_embedding_tied_head": embedding,
                "non_embedding": total - embedding}
