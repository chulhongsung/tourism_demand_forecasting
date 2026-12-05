"""Temporal Fusion Transformer (Lim, Arik, Loeff & Pfister, IJF 2021, arXiv 1912.09363) for
multi-horizon quantile forecasts.

A compact re-implementation in plain PyTorch (no pytorch-forecasting), with the paper's parts:
- variable selection networks (VSN) for the static, the encoder (past) and the decoder (future)
  inputs, so each kind of input gets its own learned weights per time step
- static covariate encoders: four context vectors from the static inputs, for variable selection,
  the LSTM initial state (h, c) and static enrichment
- LSTM encoder over the past days and decoder over the future days (sequence-to-sequence layer)
- static enrichment, interpretable multi-head attention (heads share the value projection, causal
  mask), gated residual connections and layer norms
- quantile head; the quantiles are q_mid + / - cumulative softplus offsets, so they never cross

Inputs (B = batch, L = encoder days, H = decoder days):
  static_cat (B, n_sc) long, static_real (B, n_sr)
  known_cat (B, L+H, n_kc) long, known_real (B, L+H, n_kr): known in advance for every day
  observed_real (B, L, n_or): only known up to the origin (encoder only)
Output: (B, H, n_quantiles), quantiles in increasing order.
"""
import torch
from torch import nn
import torch.nn.functional as F


class GLU(nn.Module):
    def __init__(self, d_in, d_out, dropout=0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.lin = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        return F.glu(self.lin(self.drop(x)), dim=-1)


class GRN(nn.Module):
    """Gated residual network: LayerNorm(skip(a) + GLU(W1 ELU(W2 a + W3 c)))."""

    def __init__(self, d_in, d_hidden, d_out, d_context=None, dropout=0.0):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.ctx = nn.Linear(d_context, d_hidden, bias=False) if d_context else None
        self.fc2 = nn.Linear(d_hidden, d_hidden)
        self.glu = GLU(d_hidden, d_out, dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, a, c=None):
        h = self.fc1(a)
        if self.ctx is not None and c is not None:
            h = h + self.ctx(c)
        h = self.fc2(F.elu(h))
        return self.norm(self.skip(a) + self.glu(h))


class VSN(nn.Module):
    """Variable selection: softmax weights from all (embedded) variables (+ context), each variable
    processed by its own GRN, then the weighted sum."""

    def __init__(self, n_vars, d, d_context=None, dropout=0.0):
        super().__init__()
        self.n = n_vars
        self.weights = GRN(n_vars * d, d, n_vars, d_context, dropout)
        self.var_grn = nn.ModuleList([GRN(d, d, d, None, dropout) for _ in range(n_vars)])

    def forward(self, x, c=None):
        # x: (..., n_vars, d); c: (..., d_context) broadcastable to x's leading dims
        w = torch.softmax(self.weights(x.flatten(-2), c), dim=-1)          # (..., n_vars)
        v = torch.stack([g(x[..., i, :]) for i, g in enumerate(self.var_grn)], dim=-2)
        return (w.unsqueeze(-1) * v).sum(-2), w


class InterpretableAttention(nn.Module):
    """Multi-head attention whose heads share one value projection; head outputs are averaged."""

    def __init__(self, d, heads, dropout=0.0):
        super().__init__()
        self.h, self.dk = heads, d // heads
        self.q = nn.Linear(d, self.dk * heads)
        self.k = nn.Linear(d, self.dk * heads)
        self.v = nn.Linear(d, self.dk)
        self.out = nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k, v, mask):
        B, Tq, _ = q.shape
        Tk = k.shape[1]
        q = self.q(q).view(B, Tq, self.h, self.dk).transpose(1, 2)        # (B, h, Tq, dk)
        k = self.k(k).view(B, Tk, self.h, self.dk).transpose(1, 2)
        v = self.v(v).unsqueeze(1)                                          # (B, 1, Tk, dk)
        s = q @ k.transpose(-1, -2) / self.dk ** 0.5
        s = s.masked_fill(~mask, float("-inf"))
        a = self.drop(torch.softmax(s, dim=-1))
        o = (a @ v).mean(1)                                                 # (B, Tq, dk)
        return self.out(o), a.mean(1)


class TFT(nn.Module):
    def __init__(self, static_card, known_card, n_static_real, n_known_real, n_observed_real,
                 n_quantiles=3, d=64, heads=4, dropout=0.1, mid=1):
        super().__init__()
        self.mid = mid
        self.nq = n_quantiles
        # one embedding per variable (categoricals) / one linear map per variable (reals)
        self.s_emb = nn.ModuleList([nn.Embedding(c, d) for c in static_card])
        self.k_emb = nn.ModuleList([nn.Embedding(c, d) for c in known_card])
        self.s_lin = nn.Parameter(torch.randn(n_static_real, d) * 0.1)
        self.s_bias = nn.Parameter(torch.zeros(n_static_real, d))
        self.k_lin = nn.Parameter(torch.randn(n_known_real, d) * 0.1)
        self.k_bias = nn.Parameter(torch.zeros(n_known_real, d))
        self.o_lin = nn.Parameter(torch.randn(n_observed_real, d) * 0.1)
        self.o_bias = nn.Parameter(torch.zeros(n_observed_real, d))
        n_static = len(static_card) + n_static_real
        n_known = len(known_card) + n_known_real
        self.static_vsn = VSN(n_static, d, None, dropout)
        self.ctx_select, self.ctx_enrich, self.ctx_h, self.ctx_c = (GRN(d, d, d, None, dropout) for _ in range(4))
        self.enc_vsn = VSN(n_known + n_observed_real, d, d, dropout)
        self.dec_vsn = VSN(n_known, d, d, dropout)
        self.encoder = nn.LSTM(d, d, batch_first=True)
        self.decoder = nn.LSTM(d, d, batch_first=True)
        self.lstm_glu = GLU(d, d, dropout)
        self.lstm_norm = nn.LayerNorm(d)
        self.enrich = GRN(d, d, d, d, dropout)
        self.attn = InterpretableAttention(d, heads, dropout)
        self.attn_glu = GLU(d, d, dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.ff = GRN(d, d, d, None, dropout)
        self.out_glu = GLU(d, d, 0.0)
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_quantiles)

    def forward(self, static_cat, static_real, known_cat, known_real, observed_real, n_enc):
        # static
        s = [e(static_cat[:, i]).unsqueeze(1) for i, e in enumerate(self.s_emb)]
        s.append(static_real.unsqueeze(-1) * self.s_lin + self.s_bias)
        s, w_static = self.static_vsn(torch.cat(s, dim=1))
        c_sel, c_enr = self.ctx_select(s), self.ctx_enrich(s)
        h0, c0 = self.ctx_h(s).unsqueeze(0), self.ctx_c(s).unsqueeze(0)
        # time-varying inputs
        kc = torch.stack([e(known_cat[..., i]) for i, e in enumerate(self.k_emb)], dim=-2)
        kr = known_real.unsqueeze(-1) * self.k_lin + self.k_bias
        known = torch.cat([kc, kr], dim=-2)                                 # (B, L+H, n_known, d)
        obs = observed_real.unsqueeze(-1) * self.o_lin + self.o_bias        # (B, L, n_obs, d)
        enc_in = torch.cat([known[:, :n_enc], obs], dim=-2)
        dec_in = known[:, n_enc:]
        T = known.shape[1]
        enc, w_enc = self.enc_vsn(enc_in, c_sel.unsqueeze(1).expand(-1, n_enc, -1))
        dec, w_dec = self.dec_vsn(dec_in, c_sel.unsqueeze(1).expand(-1, T - n_enc, -1))
        # sequence-to-sequence layer
        e_out, state = self.encoder(enc, (h0, c0))
        d_out, _ = self.decoder(dec, state)
        x = torch.cat([enc, dec], dim=1)
        lstm = self.lstm_norm(x + self.lstm_glu(torch.cat([e_out, d_out], dim=1)))
        # static enrichment
        enr = self.enrich(lstm, c_enr.unsqueeze(1).expand(-1, T, -1))
        # attention: decoder positions attend to the encoder and to decoder positions up to themselves
        q = enr[:, n_enc:]
        mask = torch.ones(T - n_enc, T, dtype=torch.bool, device=q.device).tril(diagonal=n_enc)
        a, attn = self.attn(q, enr, enr, mask)
        a = self.attn_norm(q + self.attn_glu(a))
        a = self.ff(a)
        out = self.out_norm(lstm[:, n_enc:] + self.out_glu(a))
        raw = self.head(out)                                                # (B, H, nq)
        # monotone quantiles: the middle one plus / minus cumulative positive gaps
        midq = raw[..., self.mid:self.mid + 1]
        lo = torch.flip(torch.cumsum(torch.flip(F.softplus(raw[..., :self.mid]), [-1]), -1), [-1])
        hi = torch.cumsum(F.softplus(raw[..., self.mid + 1:]), -1)
        q = torch.cat([midq - lo, midq, midq + hi], dim=-1)
        return q, {"static": w_static, "encoder": w_enc, "decoder": w_dec, "attention": attn}


def quantile_loss(pred, target, mask, quantiles):
    """Pinball loss averaged over the valid (mask) decoder steps and the quantiles."""
    qs = torch.as_tensor(quantiles, device=pred.device, dtype=pred.dtype)
    err = target.unsqueeze(-1) - pred
    loss = torch.maximum(qs * err, (qs - 1) * err).mean(-1)
    return (loss * mask).sum() / mask.sum().clamp(min=1)
