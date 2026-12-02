"""Temporal Fusion Transformer (Lim, Arik, Loeff & Pfister 2021, arXiv 1912.09363) in plain PyTorch.

Follows the paper's architecture: per-variable embeddings, variable selection networks (static,
encoder, decoder), static covariate encoders (selection context, enrichment context, LSTM initial
state h and c), LSTM encoder-decoder with a gated skip connection, static enrichment, interpretable
multi-head attention with a causal mask, position-wise GRN and quantile outputs.

Inputs of a batch (B samples, L encoder days, H decoder days):
  static_cat  (B, n_static_cat)  long     static_real (B, n_static_real)
  past_real   (B, L, n_past)              observed only up to the origin (target, flags)
  known_cat   (B, L+H, n_known_cat) long  known_real (B, L+H, n_known_real)
                                          known in advance for every day (calendar)
Output: (B, H, n_quantiles).
"""
import os
import random

import numpy as np
import torch
from torch import nn


def set_seed(seed: int, threads: int = 4):
    """Make a run reproducible: seed every RNG and force deterministic kernels.

    Results are bit-identical for the same seed, thread count, library versions and hardware.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GLU(nn.Module):
    def __init__(self, d_in, d_out, dropout=0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        return nn.functional.glu(self.fc(self.drop(x)), dim=-1)


class GateAddNorm(nn.Module):
    def __init__(self, d_in, d_out, dropout=0.0):
        super().__init__()
        self.glu = GLU(d_in, d_out, dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x, skip):
        return self.norm(self.glu(x) + skip)


class GRN(nn.Module):
    """Gated residual network: LayerNorm(a + GLU(W1 ELU(W2 a + W3 c)))."""

    def __init__(self, d_in, d_hidden, d_out, dropout=0.0, d_context=None):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx = nn.Linear(d_context, d_hidden, bias=False) if d_context else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.gate = GateAddNorm(d_hidden, d_out, dropout)

    def forward(self, x, context=None):
        h = self.fc1(x)
        if context is not None:
            h = h + self.ctx(context)
        h = self.fc2(nn.functional.elu(h))
        return self.gate(h, self.skip(x))


class MultiLinear(nn.Module):
    """n independent linear maps applied at once: (..., n, d_in) -> (..., n, d_out)."""

    def __init__(self, n, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, d_in, d_out))
        self.bias = nn.Parameter(torch.empty(n, d_out))
        bound = 1 / d_in ** 0.5
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        return torch.einsum("...ni,nio->...no", x, self.weight) + self.bias


class MultiGRN(nn.Module):
    """n independent GRNs (no context, d_in = d_out = d), one per variable, computed together."""

    def __init__(self, n, d, dropout):
        super().__init__()
        self.fc1, self.fc2 = MultiLinear(n, d, d), MultiLinear(n, d, d)
        self.glu = MultiLinear(n, d, 2 * d)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = self.fc2(nn.functional.elu(self.fc1(x)))
        return self.norm(nn.functional.glu(self.glu(self.drop(h)), dim=-1) + x)


class VariableSelection(nn.Module):
    """Softmax weights over the transformed variables (given an optional static context),
    each variable passed through its own GRN, then the weighted sum."""

    def __init__(self, n_vars, d, dropout, d_context=None):
        super().__init__()
        self.n_vars = n_vars
        self.flat = GRN(n_vars * d, d, n_vars, dropout, d_context)
        self.var_grns = MultiGRN(n_vars, d, dropout)

    def forward(self, x, context=None):
        # x: (..., n_vars, d); context: (..., d) broadcast to x's leading dims
        weights = torch.softmax(self.flat(x.flatten(-2), context), dim=-1)  # (..., n_vars)
        return (self.var_grns(x) * weights.unsqueeze(-1)).sum(-2), weights


class InterpretableAttention(nn.Module):
    """Multi-head attention with value weights shared across heads, heads averaged."""

    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d // n_heads
        self.q = nn.ModuleList([nn.Linear(d, self.d_head) for _ in range(n_heads)])
        self.k = nn.ModuleList([nn.Linear(d, self.d_head) for _ in range(n_heads)])
        self.v = nn.Linear(d, self.d_head)
        self.out = nn.Linear(self.d_head, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask):
        v = self.v(v)
        heads, attn = [], []
        for qh, kh in zip(self.q, self.k):
            s = qh(q) @ kh(k).transpose(1, 2) / self.d_head ** 0.5
            a = torch.softmax(s.masked_fill(mask, float("-inf")), dim=-1)
            attn.append(a)
            heads.append(self.drop(a) @ v)
        return self.out(torch.stack(heads).mean(0)), torch.stack(attn, 1)


class TFT(nn.Module):
    def __init__(self, static_cards, n_static_real, n_past_real, known_cards, n_known_real,
                 enc_len, horizon, quantiles=(0.5,), d=32, n_heads=4, dropout=0.1):
        super().__init__()
        self.enc_len, self.horizon, self.quantiles = enc_len, horizon, list(quantiles)
        # Embeddings: one d-vector per variable (categorical: lookup, real: linear map of the scalar).
        self.static_emb = nn.ModuleList([nn.Embedding(c, d) for c in static_cards])
        self.static_lin = nn.ModuleList([nn.Linear(1, d) for _ in range(n_static_real)])
        self.past_lin = nn.ModuleList([nn.Linear(1, d) for _ in range(n_past_real)])
        self.known_emb = nn.ModuleList([nn.Embedding(c, d) for c in known_cards])
        self.known_lin = nn.ModuleList([nn.Linear(1, d) for _ in range(n_known_real)])
        n_static = len(static_cards) + n_static_real
        n_known = len(known_cards) + n_known_real

        self.static_vsn = VariableSelection(n_static, d, dropout)
        self.ctx_select, self.ctx_enrich, self.ctx_h, self.ctx_c = (GRN(d, d, d, dropout) for _ in range(4))
        self.enc_vsn = VariableSelection(n_past_real + n_known, d, dropout, d_context=d)
        self.dec_vsn = VariableSelection(n_known, d, dropout, d_context=d)
        self.lstm_enc = nn.LSTM(d, d, batch_first=True)
        self.lstm_dec = nn.LSTM(d, d, batch_first=True)
        self.lstm_gate = GateAddNorm(d, d, dropout)
        self.enrich = GRN(d, d, d, dropout, d_context=d)
        self.attn = InterpretableAttention(d, n_heads, dropout)
        self.attn_gate = GateAddNorm(d, d, dropout)
        self.pos_grn = GRN(d, d, d, dropout)
        self.out_gate = GateAddNorm(d, d, 0.0)
        self.head = nn.Linear(d, len(self.quantiles))
        T = enc_len + horizon
        # Position i may attend to j <= i (encoder fully visible to every decoder step).
        self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1)[enc_len:])

    def _known(self, known_cat, known_real):
        parts = [e(known_cat[..., i]) for i, e in enumerate(self.known_emb)]
        parts += [l(known_real[..., i:i + 1]) for i, l in enumerate(self.known_lin)]
        return torch.stack(parts, -2)  # (B, T, n_known, d)

    def forward(self, static_cat, static_real, past_real, known_cat, known_real, return_weights=False):
        L = self.enc_len
        s = [e(static_cat[:, i]) for i, e in enumerate(self.static_emb)]
        s += [l(static_real[:, i:i + 1]) for i, l in enumerate(self.static_lin)]
        static, w_static = self.static_vsn(torch.stack(s, 1))
        c_sel, c_enr = self.ctx_select(static), self.ctx_enrich(static)
        c_h, c_c = self.ctx_h(static), self.ctx_c(static)

        known = self._known(known_cat, known_real)
        past = torch.stack([l(past_real[..., i:i + 1]) for i, l in enumerate(self.past_lin)], -2)
        enc_in, w_enc = self.enc_vsn(torch.cat([past, known[:, :L]], -2), c_sel[:, None])
        dec_in, w_dec = self.dec_vsn(known[:, L:], c_sel[:, None])

        state = (c_h[None].contiguous(), c_c[None].contiguous())
        enc_out, state = self.lstm_enc(enc_in, state)
        dec_out, _ = self.lstm_dec(dec_in, state)
        temporal = self.lstm_gate(torch.cat([enc_out, dec_out], 1), torch.cat([enc_in, dec_in], 1))

        enriched = self.enrich(temporal, c_enr[:, None])
        q = enriched[:, L:]
        att, att_w = self.attn(q, enriched, enriched, self.mask)
        x = self.attn_gate(att, q)
        x = self.pos_grn(x)
        x = self.out_gate(x, temporal[:, L:])
        out = self.head(x)
        if return_weights:
            return out, {"static": w_static, "encoder": w_enc, "decoder": w_dec, "attention": att_w}
        return out


def quantile_loss(pred, target, quantiles, mask):
    """Pinball loss averaged over the unmasked (sample, day) cells. pred (B, H, Q), target (B, H)."""
    q = torch.tensor(quantiles, dtype=pred.dtype)
    err = target.unsqueeze(-1) - pred
    loss = torch.maximum(q * err, (q - 1) * err).sum(-1)
    return (loss * mask).sum() / mask.sum().clamp(min=1)
