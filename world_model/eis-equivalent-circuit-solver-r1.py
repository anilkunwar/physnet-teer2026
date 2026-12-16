"""
JEPA-TEER: EIS equivalent-circuit solver.
=====================================================================
Contains: physics engine · JEPA-amortized HardPINN · synthetic pretraining ·
          L-BFGS finetune/fallback · Laplace CI · lin-KK QC · distillation ·
          Streamlit UI. No ONNX, no sibling modules.

Run:  streamlit run app.py
Deps: torch>=2.0  streamlit>=1.30  plotly  pandas  numpy  scipy

Patches applied (vs v1):
  §1 GPU support + thread throttle + progress throttle
  §2 Checkpoint reload on path change
  §3 Auto-save after training (atomic + eval history in meta)
  §4 Ω·cm² normalization
  §5 Gauss–Newton/Laplace 95% CI for R_TEER
  §6 Teacher-labeling + distillation fine-tune
  §7 Optional series-L (HF inductance) + lin-KK data-quality check
  §8 Widened ratio prior (2, 200) — k_min>1 guarantees non-degeneracy
"""
import io
import json
import math
import os
import pickle
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from plotly.subplots import make_subplots

# Stop torch from oversubscribing threads under Streamlit
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))


def pick_device(pref="auto"):
    """Device selector. Default 'auto' → cuda if available. MPS disabled (complex ops flaky)."""
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


# =========================================================================
# 1. PHYSICS ENGINE  (batch-ready: omega (B,N) or (N,), params (B,1) or scalars)
# =========================================================================
PARAM_NAMES = ["R_med", "R_mat", "R_TEER", "Q_e", "alpha_e",
               "Q_m", "alpha_m", "Q_c", "alpha_c"]

DEFAULT_RAW_INIT = torch.tensor(
    [2.30, 6.21, 7.60, -13.82, 1.00, -10.41, 0.50, -10.41, 1.00],
    dtype=torch.float32)


def cpe_impedance(Q, alpha, omega):
    omega_safe = torch.clamp(omega, min=1e-10)
    jw = torch.complex(torch.zeros_like(omega_safe), omega_safe)
    return 1.0 / (Q * torch.pow(jw, alpha))


def parallel_impedance(R, Q, alpha, omega):
    zc = cpe_impedance(Q, alpha, omega)
    return R * zc / (R + zc)


def ec_model_forward(omega, p):
    return (p["R_med"]
            + cpe_impedance(p["Q_e"], p["alpha_e"], omega)
            + parallel_impedance(p["R_mat"], p["Q_m"], p["alpha_m"], omega)
            + parallel_impedance(p["R_TEER"], p["Q_c"], p["alpha_c"], omega))


def decode_params_batch(raw):
    """raw (B,9) or (B,10) -> dict of (B,1). Hard constraints by construction.
    Column 9 (optional series-L log) is ignored here; handled in TEER_HardPINN.forward."""
    return {
        "R_med":   torch.exp(raw[:, 0:1]),
        "R_mat":   torch.exp(raw[:, 1:2]),
        "R_TEER":  torch.exp(raw[:, 2:3]),
        "Q_e":     torch.exp(raw[:, 3:4]),
        "alpha_e": torch.sigmoid(raw[:, 4:5]) * 0.9 + 0.1,
        "Q_m":     torch.exp(raw[:, 5:6]),
        "alpha_m": torch.sigmoid(raw[:, 6:7]) * 0.9 + 0.1,
        "Q_c":     torch.exp(raw[:, 7:8]),
        "alpha_c": torch.sigmoid(raw[:, 8:9]) * 0.9 + 0.1,
    }


def phys_to_raw(R_med, R_mat, R_TEER, Q_e, alpha_e, Q_m, alpha_m, Q_c, alpha_c):
    la = lambda a: math.log((a - 0.1) / (1.0 - a))
    return torch.tensor([math.log(R_med), math.log(R_mat), math.log(R_TEER),
                         math.log(Q_e), la(alpha_e), math.log(Q_m), la(alpha_m),
                         math.log(Q_c), la(alpha_c)], dtype=torch.float32)


def pinns_loss(Z_pred, Z_data, eps=1e-3, w_phase=0.3):
    lm = (torch.log(Z_pred.abs() + eps) - torch.log(Z_data.abs() + eps)) ** 2
    dp = torch.angle(Z_pred) - torch.angle(Z_data)
    dp = torch.atan2(torch.sin(dp), torch.cos(dp))
    return lm.mean() + w_phase * (dp ** 2).mean()


def masked_pinns_loss(Z_pred, Z_data, observed, eps=1e-3, w_phase=0.3):
    """Log-mag + phase on OBSERVED points only (NaN-safe: 0*NaN would poison)."""
    Z = torch.nan_to_num(Z_data)
    lm = (torch.log(Z_pred.abs() + eps) - torch.log(Z.abs() + eps)) ** 2
    dp = torch.angle(Z_pred) - torch.angle(Z)
    dp = torch.atan2(torch.sin(dp), torch.cos(dp))
    elem = lm + w_phase * dp ** 2
    m = observed.float()
    return (elem * m).sum() / m.sum().clamp(min=1.0)


# =========================================================================
# 2. PER-SAMPLE HardPINN  (polish + literature-init fallback; optional series-L)
# =========================================================================
class TEER_HardPINN(nn.Module):
    def __init__(self, raw_init=None, use_L=False):
        super().__init__()
        init = DEFAULT_RAW_INIT.clone() if raw_init is None else raw_init.detach().clone()
        self.use_L = use_L
        if use_L and init.numel() == 9:
            init = torch.cat([init, torch.tensor([math.log(1e-7)])])  # L0 = 0.1 µH
        self.raw_params = nn.Parameter(init)

    def forward(self, log_omega):            # log_omega (N,1)
        p = decode_params_batch(self.raw_params.unsqueeze(0))
        omega = torch.exp(log_omega).squeeze(-1)
        Z = ec_model_forward(omega, p).squeeze(0)
        out = {k: v.squeeze() for k, v in p.items()}
        if self.use_L:
            L = torch.exp(self.raw_params[9])
            Z = Z + torch.complex(torch.zeros_like(omega), omega * L)
            out["L"] = L
        return Z, out


def fit_lbfgs_polish(model, log_omega, Z_data, n_iter=2, max_iter=40):
    """Single-start polish from JEPA init, with rollback guard. hist[0] = init loss."""
    raw0 = model.raw_params.detach().clone()
    with torch.no_grad():
        Z0, _ = model(log_omega)
        loss0 = float(pinns_loss(Z0, Z_data).item())
    opt = optim.LBFGS([model.raw_params], lr=0.5, max_iter=max_iter,
                      line_search_fn="strong_wolfe", history_size=20)

    def closure():
        opt.zero_grad()
        Zp, _ = model(log_omega)
        loss = pinns_loss(Zp, Z_data)
        loss.backward()
        return loss

    hist = [loss0]
    for _ in range(n_iter):
        opt.step(closure)
        with torch.no_grad():
            Zp, _ = model(log_omega)
            hist.append(float(pinns_loss(Zp, Z_data).item()))
    if hist[-1] > loss0:
        with torch.no_grad():
            model.raw_params.copy_(raw0)
        hist.append(loss0)
    return hist


def fit_lbfgs_multistart(model, log_omega, Z_data, n_iter=6):
    """3-start L-BFGS from literature init (dimension-agnostic: works with or without L)."""
    base = model.raw_params.detach().clone()
    p2 = torch.zeros_like(base); p2[1] = 0.5;  p2[2] = 0.5
    p3 = torch.zeros_like(base); p3[1] = -0.5; p3[2] = 1.0
    perturbs = [torch.zeros_like(base), p2, p3]
    best_loss, best_state, best_hist = float("inf"), None, []
    for pert in perturbs:
        with torch.no_grad():
            model.raw_params.copy_(base + pert)
        opt = optim.LBFGS([model.raw_params], lr=0.8, max_iter=80,
                          line_search_fn="strong_wolfe", history_size=20)

        def closure():
            opt.zero_grad()
            Zp, _ = model(log_omega)
            loss = pinns_loss(Zp, Z_data)
            loss.backward()
            return loss

        hist = []
        for _ in range(n_iter):
            opt.step(closure)
            with torch.no_grad():
                Zp, _ = model(log_omega)
                hist.append(float(pinns_loss(Zp, Z_data).item()))
        if hist and hist[-1] < best_loss:
            best_loss, best_state, best_hist = hist[-1], model.raw_params.detach().clone(), hist
    with torch.no_grad():
        model.raw_params.copy_(best_state)
    return best_hist


# =========================================================================
# 3. JEPA-AMORTIZED HardPINN
# =========================================================================
LOGW_SHIFT, LOGW_SCALE = 6.0, 6.0
LOGZ_SHIFT, LOGZ_SCALE = 9.21, 3.0          # ln(1e4 Ohm); FIXED, never per-sweep


def make_tokens(log_omega, Z_data):
    Z = torch.nan_to_num(Z_data)
    log_mag = torch.log(Z.abs() + 1e-3)
    phase = torch.angle(Z)
    return torch.stack([
        (log_omega - LOGW_SHIFT) / LOGW_SCALE,
        (log_mag - LOGZ_SHIFT) / LOGZ_SCALE,
        torch.sin(phase), torch.cos(phase),
    ], dim=-1)


class EISPatchEncoder(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(4, d_model)
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=2 * d_model, dropout=0.1,
            batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens, pad_mask=None):
        h = self.input_proj(tokens)
        if pad_mask is not None:
            h = torch.where(pad_mask.unsqueeze(-1), self.mask_token, h)
        return self.transformer(h, src_key_padding_mask=pad_mask)


class JEPA_TEER_HardPINN(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=3):
        super().__init__()
        self.config = dict(d_model=d_model, nhead=nhead, num_layers=num_layers)
        self.context_encoder = EISPatchEncoder(d_model, nhead, num_layers)
        self.target_encoder = EISPatchEncoder(d_model, nhead, num_layers)
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.predictor = nn.Sequential(
            nn.Linear(d_model + 1, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.param_head = nn.Sequential(
            nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 9))
        nn.init.zeros_(self.param_head[-1].weight)
        nn.init.zeros_(self.param_head[-1].bias)
        self.register_buffer("base_raw_init", DEFAULT_RAW_INIT.clone())

    @torch.no_grad()
    def update_target_encoder(self, momentum=0.996):
        for pc, pt in zip(self.context_encoder.parameters(),
                          self.target_encoder.parameters()):
            pt.data.mul_(momentum).add_(pc.data, alpha=1.0 - momentum)

    def forward(self, log_omega, Z_data, observed=None, jepa_mask=None):
        B, N = log_omega.shape
        if observed is None:
            observed = torch.ones(B, N, dtype=torch.bool, device=log_omega.device)
        tokens = make_tokens(log_omega, Z_data)
        ctx_pad = ~observed
        if jepa_mask is not None:
            ctx_pad = ctx_pad | jepa_mask
        ctx = self.context_encoder(tokens, pad_mask=ctx_pad)
        vis = (~ctx_pad).float().unsqueeze(-1)
        pooled = (ctx * vis).sum(1) / vis.sum(1).clamp(min=1.0)
        raw = self.base_raw_init.unsqueeze(0) + self.param_head(pooled)
        params = decode_params_batch(raw)
        Z_pred = ec_model_forward(torch.exp(log_omega), params)

        jepa_loss = torch.zeros((), device=log_omega.device)
        if self.training and jepa_mask is not None:
            tgt_pos = jepa_mask & observed
            if tgt_pos.any():
                with torch.no_grad():
                    tgt = self.target_encoder(tokens, pad_mask=~observed)
                lw = ((log_omega - LOGW_SHIFT) / LOGW_SCALE).unsqueeze(-1)
                pred_in = torch.cat([pooled.unsqueeze(1).expand(-1, N, -1), lw], dim=-1)
                pred = self.predictor(pred_in)
                jepa_loss = F.smooth_l1_loss(
                    F.normalize(pred[tgt_pos], dim=-1),
                    F.normalize(tgt[tgt_pos], dim=-1))
        return Z_pred, params, raw, jepa_loss


# =========================================================================
# 4. SYNTHETIC CORPUS  (widened ratio prior breaks block-exchange symmetry)
# =========================================================================
PRIORS = {
    "R_med": (5., 50.), "R_mat": (1e2, 2e3),
    "Q_e": (1e-7, 1e-5), "Q_m": (1e-6, 1e-4), "Q_c": (1e-6, 1e-4),
    "alpha_e": (0.60, 0.95), "alpha_m": (0.50, 0.90), "alpha_c": (0.70, 0.98),
}


def sample_batch(B, N, device, ordered=True, ratio=(2., 200.)):
    """ratio = (k_min, k_max) for R_TEER = R_mat * logU(k_min, k_max).
    k_min > 1 guarantees the swapped ratio 1/k < 1 is outside prior support."""
    def logu(lo, hi):
        return torch.exp(math.log(lo) + (math.log(hi) - math.log(lo))
                         * torch.rand(B, 1, device=device))

    def uni(a, b):
        return a + (b - a) * torch.rand(B, 1, device=device)

    R_mat = logu(*PRIORS["R_mat"])
    R_TEER = R_mat * logu(*ratio) if ordered else logu(2e2, 5e4)

    p = {"R_med": logu(*PRIORS["R_med"]), "R_mat": R_mat, "R_TEER": R_TEER,
         "Q_e": logu(*PRIORS["Q_e"]), "Q_m": logu(*PRIORS["Q_m"]),
         "Q_c": logu(*PRIORS["Q_c"]),
         "alpha_e": uni(*PRIORS["alpha_e"]), "alpha_m": uni(*PRIORS["alpha_m"]),
         "alpha_c": uni(*PRIORS["alpha_c"])}

    fmin = torch.pow(10., uni(math.log10(0.05), math.log10(1.0)))
    fmax = torch.pow(10., uni(math.log10(3e4), math.log10(2e5)))
    t = torch.linspace(0, 1, N, device=device).unsqueeze(0)
    freq = fmin * (fmax / fmin) ** t
    omega = 2 * math.pi * freq
    log_omega = torch.log(omega)
    Z = ec_model_forward(omega, p)

    sig_m = uni(0.002, 0.02)
    sig_p = uni(0.2, 1.0) * (math.pi / 180)
    mag = Z.abs() * torch.exp(torch.randn(B, N, device=device) * sig_m)
    ph = torch.angle(Z) + torch.randn(B, N, device=device) * sig_p
    for b in range(B):                       # sparse gross outliers (~30% of sweeps)
        if float(torch.rand(())) < 0.3:
            k = int(torch.randint(1, 4, (1,)))
            idx = torch.randperm(N, device=device)[:k]
            mag[b, idx] *= torch.exp(0.2 * torch.randn(k, device=device))
    Z_noisy = torch.polar(mag, ph)

    observed = torch.rand(B, N, device=device) < uni(0.7, 1.0)
    observed[:, 0] = True
    observed[:, -1] = True

    jepa_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
    for b in range(B):
        n_obs = int(observed[b].sum())
        if n_obs < 12:
            continue
        L = int(round(N * float(0.1 + 0.3 * torch.rand(()))))
        L = max(2, min(L, n_obs - 6))
        start = int(torch.randint(0, N - L + 1, (1,)))
        block = torch.zeros(N, dtype=torch.bool, device=device)
        block[start:start + L] = True
        m = block & observed[b]
        if int(m.sum()) >= 1 and n_obs - int(m.sum()) >= 5:
            jepa_mask[b] = m

    la = lambda a: torch.log((a - 0.1) / (1.0 - a))
    raw_true = torch.cat([
        torch.log(p["R_med"]), torch.log(p["R_mat"]), torch.log(p["R_TEER"]),
        torch.log(p["Q_e"]), la(p["alpha_e"]),
        torch.log(p["Q_m"]), la(p["alpha_m"]),
        torch.log(p["Q_c"]), la(p["alpha_c"])], dim=1)

    return dict(log_omega=log_omega, Z=Z_noisy, observed=observed,
                jepa_mask=jepa_mask, raw_true=raw_true, freq=freq)


@torch.no_grad()
def evaluate(model, val_batches):
    """R_total error alongside R_TEER error exposes block-split ambiguity."""
    model.eval()
    rel, logerr, rtot, recs = [], [], [], []
    for vb in val_batches:
        Zp, _, raw, _ = model(vb["log_omega"], vb["Z"], observed=vb["observed"])
        recs.append(float(masked_pinns_loss(Zp, vb["Z"], vb["observed"])))
        rp, rt = torch.exp(raw[:, 2]), torch.exp(vb["raw_true"][:, 2])
        rel.append(((rp - rt).abs() / rt).cpu())
        logerr.append((torch.log(rp) - torch.log(rt)).abs().cpu())
        sp = torch.exp(raw[:, 1]) + rp
        st_ = torch.exp(vb["raw_true"][:, 1]) + rt
        rtot.append(((sp - st_).abs() / st_).cpu())
    model.train()
    rel, logerr, rtot = torch.cat(rel), torch.cat(logerr), torch.cat(rtot)
    return dict(rec=float(np.mean(recs)),
                rteer_med=float(rel.median()), rteer_p90=float(rel.quantile(0.9)),
                rteer_logmed=float(logerr.median()), rtotal_med=float(rtot.median()))


def train_jepa(steps, batch_size, ordered, sup_weight, lambda_jepa, lr,
               d_model=128, layers=3, heads=4, eval_every=250, seed=0,
               progress_cb=None, log_cb=None, device=None, ratio=(2., 200.)):
    device = pick_device(device or "auto")
    torch.manual_seed(seed + 999)
    val = [sample_batch(batch_size, 64, device, ordered, ratio) for _ in range(3)]
    torch.manual_seed(seed)

    model = JEPA_TEER_HardPINN(d_model, heads, layers).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    warmup = max(20, steps // 20)

    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        t = (s - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t))

    sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    best, best_state, best_meta = float("inf"), None, {}
    history = []                             # full eval history for provenance
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        N = int(torch.randint(40, 81, (1,)))
        b = sample_batch(batch_size, N, device, ordered, ratio)
        Zp, _, raw, l_jepa = model(b["log_omega"], b["Z"], b["observed"], b["jepa_mask"])
        l_rec = masked_pinns_loss(Zp, b["Z"], b["observed"])
        loss = l_rec + lambda_jepa * l_jepa
        if sup_weight > 0:
            loss = loss + sup_weight * F.huber_loss(raw, b["raw_true"], delta=0.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        m = 1.0 - (1.0 - 0.996) * 0.5 * (1 + math.cos(math.pi * step / steps))
        model.update_target_encoder(m)

        if step % eval_every == 0 or step == steps:
            ev = evaluate(model, val)
            history.append(dict(step=step, **ev))
            if log_cb:
                log_cb(f"step {step}/{steps} · rec {ev['rec']:.4f} · "
                       f"R_TEER med {ev['rteer_med']:.1%} (p90 {ev['rteer_p90']:.0%}) · "
                       f"|Δln R| med {ev['rteer_logmed']:.2f} · "
                       f"R_total med {ev['rtotal_med']:.1%} · {time.time()-t0:.0f}s")
            if ev["rteer_med"] < best:
                best = ev["rteer_med"]
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_meta = dict(step=step, val=ev, history=history,
                                 args=dict(steps=steps, batch_size=batch_size,
                                           ordered=ordered, sup_weight=sup_weight,
                                           lambda_jepa=lambda_jepa, lr=lr,
                                           ratio=ratio, seed=seed))
        if progress_cb and (step % 10 == 0 or step == steps):   # throttle: 1500→150 msgs
            progress_cb(step / steps)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_meta


# =========================================================================
# 5. RESEARCH UTILITIES  (save · CI · KK · distillation)
# =========================================================================
def save_ckpt(model, meta, path):
    """Atomic checkpoint write (never leaves a half-written file)."""
    tmp = path + ".tmp"
    torch.save({"state_dict": model.state_dict(), "config": model.config, "meta": meta}, tmp)
    os.replace(tmp, path)


def teer_confidence(raw_final, log_omega, Z_data, ridge=1e-8):
    """95% CI for R_TEER at a least-squares optimum (Laplace / Gauss–Newton).
    cov ≈ σ²(JᵀJ)⁻¹ where J is the Jacobian of [log-mag, √0.3·phase] residuals.
    A near-singular JᵀJ (exchange degeneracy) correctly explodes the interval.
    Returns (R, lo95, hi95, sigma_ln)."""
    raw = raw_final.detach().clone().requires_grad_(True)
    d = raw.numel()                                   # 9, or 10 with series L
    w = torch.exp(log_omega).squeeze(-1).unsqueeze(0)  # (1,n)

    def residuals(r):
        p = decode_params_batch(r.unsqueeze(0))
        Zp = ec_model_forward(w, p)[0]
        if d > 9:
            Zp = Zp + torch.complex(torch.zeros_like(w[0]), w[0] * torch.exp(r[9]))
        lm = torch.log(Zp.abs() + 1e-3) - torch.log(Z_data.abs() + 1e-3)
        dp = torch.angle(Zp) - torch.angle(Z_data)
        dp = torch.atan2(torch.sin(dp), torch.cos(dp))
        return torch.cat([lm, math.sqrt(0.3) * dp])    # rᵀr = n · pinns_loss

    r0 = residuals(raw).detach()
    J = torch.autograd.functional.jacobian(residuals, raw)      # (2n, d)
    dof = max(1, r0.numel() - d)
    sigma2 = float(r0 @ r0) / dof
    cov = sigma2 * torch.linalg.inv(J.T @ J + ridge * torch.eye(d))
    s_ln = float(cov[2, 2].clamp(min=0).sqrt())
    R = float(torch.exp(raw[2].detach()))
    return R, R * math.exp(-1.96 * s_ln), R * math.exp(1.96 * s_ln), s_ln


def kk_check(freq, zr, zi, ext_decades=1.0, pts_per_decade=2):
    """Lin-KK data-quality test (Boukamp-style passive Voigt ladder + series C).
    Returns (weighted RMS rel. residual, per-point rel. residual).
    >2% → drift/nonlinearity; 2–5% caution."""
    from scipy.optimize import nnls
    w = 2 * np.pi * freq
    mag = np.abs(zr + 1j * zi)
    taus = np.geomspace(1 / w.max() * 10 ** (-ext_decades),
                        1 / w.min() * 10 ** (ext_decades),
                        int(np.ceil(np.log10(w.max() / w.min()) * pts_per_decade)) + 1
                        + 2 * int(ext_decades * pts_per_decade))
    ones, zeros = np.ones_like(w), np.zeros_like(w)
    A_re = np.column_stack([ones] + [1 / (1 + (w * t) ** 2) for t in taus] + [zeros])
    A_im = np.column_stack([zeros] + [-w * t / (1 + (w * t) ** 2) for t in taus] + [-1 / w])
    A = np.vstack([A_re, A_im])
    b = np.concatenate([zr, zi])
    wt = np.concatenate([1 / mag, 1 / mag])
    coef, _ = nnls(A * wt[:, None], b * wt)
    pred = A @ coef
    rel_rms = float(np.sqrt(np.mean(((pred - b) * wt) ** 2)))
    dr = (pred[:len(w)] - zr) / mag
    di = (pred[len(w):] - zi) / mag
    return rel_rms, np.sqrt(dr ** 2 + di ** 2)


def collate(sweeps):
    """Pad variable-length sweeps; padding marked unobserved (never attended)."""
    B = len(sweeps)
    Nmax = max(len(s["freq"]) for s in sweeps)
    lo = torch.zeros(B, Nmax)
    Z = torch.zeros(B, Nmax, dtype=torch.cfloat)
    obs = torch.zeros(B, Nmax, dtype=torch.bool)
    for b, s in enumerate(sweeps):
        n = len(s["freq"])
        lo[b, :n] = torch.tensor(np.log(2 * np.pi * s["freq"]), dtype=torch.float32)
        Z[b, :n] = torch.complex(torch.tensor(s["zr"], dtype=torch.float32),
                                 torch.tensor(s["zi"], dtype=torch.float32))
        obs[b, :n] = True
    return lo, Z, obs


def make_pseudo_labels(sweeps, n_iter=6):
    """L-BFGS teacher (Model 3) on real sweeps -> (B,9) raw pseudo-labels."""
    labels = []
    for s in sweeps:
        lo = torch.tensor(np.log(2 * np.pi * s["freq"]), dtype=torch.float32).unsqueeze(1)
        Z = torch.complex(torch.tensor(s["zr"], dtype=torch.float32),
                          torch.tensor(s["zi"], dtype=torch.float32))
        m = TEER_HardPINN()
        fit_lbfgs_multistart(m, lo, Z, n_iter=n_iter)
        labels.append(m.raw_params.detach().clone())
    return torch.stack(labels)


@torch.no_grad()
def teacher_agreement(model, sweeps, labels):
    lo, Z, obs = collate(sweeps)
    dev = next(model.parameters()).device
    _, _, raw, _ = model(lo.to(dev), Z.to(dev), observed=obs.to(dev))
    dln = (raw[:, 2].cpu() - labels[:, 2]).abs()   # |Δln R_TEER|, symmetric
    return dict(med_dln=float(dln.median()), p90_dln=float(dln.quantile(0.9)),
                within_10pct=float((dln < 0.1).float().mean()))


def finetune_distill(model, sweeps, labels, steps=300, lr=1e-4, anchor_w=0.5):
    """Distill teacher params into the head; synthetic anchor prevents forgetting."""
    dev = next(model.parameters()).device
    lo, Z, obs = collate(sweeps)
    lo, Z, obs, labels = lo.to(dev), Z.to(dev), obs.to(dev), labels.to(dev)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = optim.AdamW(trainable, lr=lr)
    model.train()
    for _ in range(steps):
        _, _, raw, _ = model(lo, Z, observed=obs)
        loss = F.huber_loss(raw, labels, delta=0.3)
        if anchor_w > 0:
            b = sample_batch(32, 64, dev, ordered=True)
            Zp, _, raw_a, _ = model(b["log_omega"], b["Z"], b["observed"], b["jepa_mask"])
            loss = loss + anchor_w * (masked_pinns_loss(Zp, b["Z"], b["observed"])
                                      + F.huber_loss(raw_a, b["raw_true"], delta=0.5))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        model.update_target_encoder(0.999)
    model.eval()
    return model


# =========================================================================
# 6. STREAMLIT UI
# =========================================================================
st.set_page_config(page_title="JEPA-TEER: EIS Solver", layout="wide")
st.title("JEPA-TEER: Amortized EIS Equivalent-Circuit Solver")
st.caption("Single file · instant JEPA · L-BFGS polish · Laplace CI · lin-KK QC · hard physics")

# ---------------- sidebar: model ----------------
st.sidebar.header("1. Model")
ckpt_path = st.sidebar.text_input("Checkpoint path", "jepa_teer.pt")


def load_ckpt(source):
    ckpt = torch.load(source, map_location="cpu", weights_only=True)
    m = JEPA_TEER_HardPINN(**ckpt["config"])
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, ckpt.get("meta", {})


def _stamp(path):
    return os.path.getmtime(path) if os.path.isfile(path) else None


if "jepa" not in st.session_state:
    st.session_state.jepa, st.session_state.meta = None, {}
    if _stamp(ckpt_path) is not None:
        try:
            st.session_state.jepa, st.session_state.meta = load_ckpt(ckpt_path)
            st.session_state.model_id = f"{ckpt_path}:{_stamp(ckpt_path)}"
        except Exception as e:
            st.sidebar.error(f"Checkpoint load failed: {e}")

if st.sidebar.button("Load / reload from path"):
    try:
        st.session_state.jepa, st.session_state.meta = load_ckpt(ckpt_path)
        st.session_state.model_id = f"{ckpt_path}:{_stamp(ckpt_path)}"
        st.session_state.pop("results", None)
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Load failed: {e}")

up = st.sidebar.file_uploader("…or upload a .pt checkpoint", type=["pt", "pth"])
if up is not None and st.sidebar.button("Load uploaded checkpoint"):
    try:
        st.session_state.jepa, st.session_state.meta = load_ckpt(io.BytesIO(up.getvalue()))
        st.session_state.model_id = f"upload:{time.time()}"
        st.rerun()
    except Exception as e:
        st.sidebar.error(f"Load failed: {e}")

jepa_model = st.session_state.jepa
have_model = jepa_model is not None
if have_model:
    v = st.session_state.meta.get("val", {})
    msg = f"Model ready · step {st.session_state.meta.get('step','?')}"
    if "rteer_med" in v:
        msg += f" · R_TEER med err {v['rteer_med']:.1%}"
        if "rtotal_med" in v:
            msg += f" · R_total {v['rtotal_med']:.1%}"
        if "rteer_logmed" in v:
            msg += f" · |Δln R| med {v['rteer_logmed']:.2f}"
    st.sidebar.success(msg)
    if v.get("rteer_med", 0) > 0.25:
        st.sidebar.warning("⚠️ R_TEER error >25%: instant mode unreliable. "
                           "Use polish mode, or retrain with ordered prior + wider ratio.")
    modes = ["⚡ Instant (JEPA)", "🎯 JEPA + L-BFGS polish", "🧮 L-BFGS only"]
else:
    st.sidebar.info("No model loaded — train below or use L-BFGS-only mode.")
    modes = ["🧮 L-BFGS only"]
mode = st.sidebar.radio("Inference mode", modes)

polish_steps = 2
if "polish" in mode:
    polish_steps = st.sidebar.slider("Polish L-BFGS iterations", 1, 4, 2)

use_L = st.sidebar.checkbox("Fit series inductance L (HF tail, polish/fallback only)",
                            value=False,
                            help="Adds a 10th parameter (series L) absorbed by the "
                                 "L-BFGS polish. JEPA head stays 9-dim.")

with st.sidebar.expander("🏋️ Pretrain on synthetic sweeps (in-app)"):
    t_steps = st.number_input("Steps", 200, 20000, 1500, step=100)
    t_bs = st.number_input("Batch size", 8, 128, 48, step=8)
    t_ordered = st.checkbox("Ordered prior (R_TEER ≫ R_mat)", value=True,
                            help="Breaks the exact block-exchange symmetry that "
                                 "otherwise makes R_TEER unidentifiable.")
    col1, col2 = st.columns(2)
    with col1:
        k_min = st.number_input("k_min (R_TEER/R_mat)", 1.5, 50.0, 2.0, 0.5,
                                help="Must be >1 to guarantee non-degeneracy.")
    with col2:
        k_max = st.number_input("k_max", 10.0, 1000.0, 200.0, 10.0)
    t_sup = st.slider("Supervision weight (synthetic truth)", 0.0, 2.0, 1.0, 0.1)
    t_lam = st.slider("λ_JEPA", 0.0, 1.0, 0.1, 0.05)
    t_lr = st.slider("Learning rate", 1e-4, 5e-3, 1e-3, format="%.1e")
    t_dev = st.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
    st.caption("CPU ≈ 0.3 s/step at B=64 → 1500 steps ≈ 7 min. Auto-saves to checkpoint path.")
    if st.button("Start pretraining", type="primary"):
        bar, logbox = st.progress(0.0), st.empty()
        logs = []

        def _log(msg):
            logs.append(msg)
            logbox.text("\n".join(logs[-8:]))

        with st.spinner("Pretraining…"):
            m, meta = train_jepa(int(t_steps), int(t_bs), t_ordered, t_sup, t_lam, t_lr,
                                 device=t_dev, ratio=(float(k_min), float(k_max)),
                                 progress_cb=lambda f: bar.progress(f), log_cb=_log)
        st.session_state.jepa, st.session_state.meta = m, meta
        try:
            save_ckpt(m, meta, ckpt_path)
            st.session_state.model_id = f"{ckpt_path}:{os.path.getmtime(ckpt_path)}"
        except Exception as e:
            st.sidebar.warning(f"Auto-save failed: {e}")
        buf = io.BytesIO()
        torch.save({"state_dict": m.state_dict(), "config": m.config, "meta": meta}, buf)
        st.session_state.ckpt_bytes = buf.getvalue()
        bar.empty()
        st.rerun()

if st.session_state.get("ckpt_bytes"):
    st.sidebar.download_button("⬇ Download trained .pt", st.session_state.ckpt_bytes,
                               file_name="jepa_teer.pt", mime="application/octet-stream")

with st.sidebar.expander("L-BFGS-only initial guess", expanded=not have_model):
    r_med = st.number_input("R_med (Ω)", value=10.0)
    r_mat = st.number_input("R_mat (Ω)", value=500.0)
    r_teer = st.number_input("R_TEER (Ω)", value=2000.0)
    q_e = st.number_input("Q_e", value=1e-6, format="%.2e")
    q_mc = st.number_input("Q_m / Q_c", value=3e-5, format="%.2e")

# ---------------- sidebar: data ----------------
st.sidebar.header("2. Data")
area_cm2 = st.sidebar.number_input("Membrane area (cm²) — 0 = raw Ω",
                                   min_value=0.0, value=0.0, step=0.01, format="%.3f")
f_cut = st.sidebar.number_input("Ignore f above (Hz), 0 = keep all",
                                min_value=0.0, value=0.0, step=100.0, format="%.0f")
files = st.sidebar.file_uploader("EIS CSVs (batch supported)", type=["csv"],
                                 accept_multiple_files=True)
if st.sidebar.button("Reset results"):
    for k in ["results", "sig", "inst_ms"]:
        st.session_state.pop(k, None)
    st.rerun()


# ---------------- data helpers ----------------
def read_sweeps(files, f_cut=0.0):
    sweeps, errors = [], []
    for f in files:
        try:
            df = pd.read_csv(f)
            if not {"freq", "Z_real", "Z_imag"}.issubset(df.columns):
                errors.append(f"{f.name}: missing required columns")
                continue
            df = df.sort_values("freq")
            freq = df["freq"].to_numpy(float)
            zr = df["Z_real"].to_numpy(float)
            zi = df["Z_imag"].to_numpy(float)
            ok = np.isfinite(freq) & (freq > 0) & np.isfinite(zr) & np.isfinite(zi)
            if f_cut > 0:
                ok &= (freq <= f_cut)
            if ok.sum() < 5:
                errors.append(f"{f.name}: fewer than 5 valid points after filtering")
                continue
            sweeps.append(dict(name=f.name, freq=freq[ok], zr=zr[ok], zi=zi[ok]))
        except Exception as e:
            errors.append(f"{f.name}: {e}")
    return sweeps, errors


def run_pipeline(sweeps, mode, polish_steps, jepa_model, init_raw, use_L=False):
    """Combined pipeline: device routing (§1), KK QC (§7b), Laplace CI (§5), series-L (§7a)."""
    lo, Z, obs = collate(sweeps)
    dev = next(jepa_model.parameters()).device if jepa_model is not None else torch.device("cpu")
    lo, Z, obs = lo.to(dev), Z.to(dev), obs.to(dev)
    raw_inst, inst_ms = None, None
    if jepa_model is not None and "L-BFGS only" not in mode:
        t0 = time.perf_counter()
        with torch.no_grad():
            _, _, raw_inst, _ = jepa_model(lo, Z, observed=obs)
        inst_ms = 1000 * (time.perf_counter() - t0)
        raw_inst = raw_inst.cpu()
    lo, Z, obs = lo.cpu(), Z.cpu(), obs.cpu()

    out = []
    for b, s in enumerate(sweeps):
        n = len(s["freq"])
        lo_b, Z_b = lo[b, :n].unsqueeze(1), Z[b, :n]
        res = dict(name=s["name"], n=n)
        res["kk"], _ = kk_check(s["freq"], s["zr"], s["zi"])
        if raw_inst is not None:
            res["raw_instant"] = raw_inst[b].detach().clone()
        m = None
        if "polish" in mode:
            m = TEER_HardPINN(raw_init=raw_inst[b].clone(), use_L=use_L)
            res["polish_hist"] = fit_lbfgs_polish(m, lo_b, Z_b, n_iter=polish_steps)
        elif "Instant" in mode:
            res["raw_final"] = raw_inst[b].detach().clone()
        else:
            m = TEER_HardPINN(raw_init=init_raw, use_L=use_L)
            res["polish_hist"] = fit_lbfgs_multistart(m, lo_b, Z_b, n_iter=6)
        with torch.no_grad():
            if m is not None:
                res["raw_final"] = m.raw_params.detach().clone()
                Zf, pf = m(lo_b)
                res["params_final"] = {k: float(v) for k, v in pf.items()}
            else:
                pf = decode_params_batch(res["raw_final"].unsqueeze(0))
                Zf = ec_model_forward(torch.exp(lo_b).squeeze(-1).unsqueeze(0), pf)[0]
                res["params_final"] = {k: float(v.item()) for k, v in pf.items()}
            Zi = None
            if res.get("raw_instant") is not None:
                pi = decode_params_batch(res["raw_instant"].unsqueeze(0))
                Zi = ec_model_forward(torch.exp(lo_b).squeeze(-1).unsqueeze(0), pi)[0]
        mag = Z_b.abs()
        res["rel_final"] = float(((Zf.abs() - mag).abs() / mag).mean())
        res["rel_instant"] = (float(((Zi.abs() - mag).abs() / mag).mean())
                              if Zi is not None else None)
        res["Z_final"], res["Z_instant"] = Zf, Zi
        if "polish_hist" in res:                       # CI only at an LS optimum
            try:
                _, lo95, hi95, s_ln = teer_confidence(res["raw_final"], lo_b, Z_b)
                res["ci95"], res["sigma_ln"] = (lo95, hi95), s_ln
            except Exception:
                res["ci95"], res["sigma_ln"] = None, None
        out.append(res)
    return out, inst_ms


# ---------------- main ----------------
if not files:
    st.info("Upload CSVs with columns `freq` (Hz), `Z_real` (Ω), `Z_imag` (Ω, negative "
            "for capacitive). No model yet? Use **L-BFGS only**, or pretrain in the "
            "sidebar (ordered prior ON, k_min>1) and then use instant/polish modes.")
    st.stop()

sweeps, errors = read_sweeps(files, f_cut=f_cut)
for e in errors:
    st.error(e)
if not sweeps:
    st.stop()

# stale-results guard: use_L and f_cut change the fit; area does not
sig = (tuple((f.name, f.size) for f in files), mode, polish_steps, use_L, f_cut,
       st.session_state.get("model_id"), r_med, r_mat, r_teer, q_e, q_mc)
if st.session_state.get("sig") != sig:
    st.session_state.pop("results", None)
    st.session_state.sig = sig

# ---- validate & adapt expander (needs sweeps + model) ----
with st.sidebar.expander("🔬 Validate & adapt to real data"):
    if have_model and st.button("Teacher-label + validate"):
        labels = make_pseudo_labels(sweeps)
        n_hold = max(1, len(sweeps) // 5) if len(sweeps) >= 5 else 0
        if n_hold:
            tr, ho = sweeps[:-n_hold], sweeps[-n_hold:]
            lab_tr, lab_ho = labels[:-n_hold], labels[-n_hold:]
        else:
            tr, ho, lab_tr, lab_ho = sweeps, sweeps, labels, labels
            st.caption("⚠ <5 sweeps: holdout is in-sample (optimistic).")
        before = teacher_agreement(jepa_model, ho, lab_ho)
        st.session_state.adapt = (tr, lab_tr, ho, lab_ho, before)
        st.json({"holdout_before": before, "n_holdout": len(ho)})
    if st.session_state.get("adapt") and st.button("Distill fine-tune (300 steps)"):
        tr, lab_tr, ho, lab_ho, before = st.session_state.adapt
        m = finetune_distill(st.session_state.jepa, tr, lab_tr)
        after = teacher_agreement(m, ho, lab_ho)
        meta = st.session_state.meta
        meta["finetuned"] = dict(before=before, after=after)
        try:
            save_ckpt(m, meta, ckpt_path)
            st.session_state.model_id = f"{ckpt_path}:{os.path.getmtime(ckpt_path)}"
        except Exception as e:
            st.warning(f"Save failed: {e}")
        st.session_state.jepa = m
        st.session_state.meta = meta
        st.json({"holdout_after": after})
        st.rerun()

if st.button("Run extraction", type="primary"):
    with st.spinner("Solving…"):
        init_raw = phys_to_raw(max(r_med, 1e-9), max(r_mat, 1e-9), max(r_teer, 1e-9),
                               max(q_e, 1e-15), 0.76, max(q_mc, 1e-15), 0.66,
                               max(q_mc, 1e-15), 0.76)
        results, inst_ms = run_pipeline(sweeps, mode, polish_steps, jepa_model,
                                        init_raw, use_L=use_L)
        st.session_state.results, st.session_state.inst_ms = results, inst_ms
    st.rerun()

results = st.session_state.get("results")
if results is None:
    st.info("Click **Run extraction**.")
    st.stop()

if st.session_state.get("inst_ms") is not None:
    st.caption(f"⚡ JEPA batched inference: **{st.session_state.inst_ms:.1f} ms** "
               f"for {len(results)} sweep(s)")

# ---- batch summary table ----
rows = []
for r in results:
    row = dict(file=r["name"], n_points=r["n"],
               R_TEER_final_Ohm=r["params_final"]["R_TEER"],
               rel_err_final=r["rel_final"])
    if area_cm2 > 0:
        row["TEER_Ohm_cm2"] = r["params_final"]["R_TEER"] * area_cm2
    if r.get("raw_instant") is not None:
        pi = decode_params_batch(r["raw_instant"].unsqueeze(0))
        row["R_TEER_instant_Ohm"] = float(pi["R_TEER"].item())
        row["rel_err_instant"] = r["rel_instant"]
        if "polish_hist" in r and r["rel_instant"] is not None:
            row["polish_gain_%"] = (100 * (r["rel_instant"] - r["rel_final"])
                                    / max(r["rel_instant"], 1e-12))
    if r.get("ci95") is not None:
        lo95, hi95 = r["ci95"]
        if area_cm2 > 0:
            lo95, hi95 = lo95 * area_cm2, hi95 * area_cm2
        row["R_TEER_CI95"] = f"[{lo95:.0f}, {hi95:.0f}]"
        if r.get("sigma_ln", 0) > 0.25:
            row["weak_id"] = "⚠"
    if r.get("kk") is not None:
        row["KK_res_%"] = f"{r['kk']*100:.1f}"
        if r["kk"] > 0.05:
            row["KK_flag"] = "⚠ drift"
    rows.append(row)
st.subheader("Batch results")
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# ---- per-sweep detail ----
names = [r["name"] for r in results]
sel = st.selectbox("Inspect sweep", names)
idx = names.index(sel)
r, s = results[idx], sweeps[idx]
params_instant = None
if r.get("raw_instant") is not None:
    params_instant = {k: float(v.item()) for k, v in
                      decode_params_batch(r["raw_instant"].unsqueeze(0)).items()}

zf = r["Z_final"].numpy()
zi = r["Z_instant"].numpy() if r["Z_instant"] is not None else None
mag = np.abs(s["zr"] + 1j * s["zi"])

fig = make_subplots(rows=1, cols=2, subplot_titles=("Nyquist", "Bode |Z|"))
fig.add_trace(go.Scatter(x=s["zr"], y=-s["zi"], mode="markers", name="Measured",
                         marker=dict(color="black", size=6)), 1, 1)
if zi is not None:
    fig.add_trace(go.Scatter(x=zi.real, y=-zi.imag, mode="lines", name="JEPA instant",
                             line=dict(color="orange", width=2)), 1, 1)
fig.add_trace(go.Scatter(x=zf.real, y=-zf.imag, mode="lines", name="Final fit",
                         line=dict(color="red", width=3)), 1, 1)
fig.add_trace(go.Scatter(x=s["freq"], y=mag, mode="markers", name="Measured",
                         marker=dict(color="black", size=6), showlegend=False), 1, 2)
if zi is not None:
    fig.add_trace(go.Scatter(x=s["freq"], y=np.abs(zi), mode="lines", name="JEPA instant",
                             line=dict(color="orange", width=2), showlegend=False), 1, 2)
fig.add_trace(go.Scatter(x=s["freq"], y=np.abs(zf), mode="lines", name="Final fit",
                         line=dict(color="red", width=3), showlegend=False), 1, 2)
fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=1, col=2)
fig.update_xaxes(title_text="Z' (Ω)", row=1, col=1)
fig.update_yaxes(title_text="-Z'' (Ω)", row=1, col=1)
fig.update_yaxes(title_text="|Z| (Ω)", type="log", row=1, col=2)
fig.update_layout(height=480, template="plotly_white")
st.plotly_chart(fig, use_container_width=True)

c1, c2 = st.columns([1, 2])
with c1:
    pf = r["params_final"]
    teer_val = pf['R_TEER'] * area_cm2 if area_cm2 > 0 else pf['R_TEER']
    teer_label = "TEER (Ω·cm²)" if area_cm2 > 0 else "R_TEER (Ω)"
    if params_instant is not None and "polish_hist" in r:
        inst_val = params_instant['R_TEER'] * area_cm2 if area_cm2 > 0 else params_instant['R_TEER']
        st.metric(teer_label, f"{teer_val:.1f}",
                  delta=f"{teer_val - inst_val:+.1f} vs instant")
    else:
        st.metric(teer_label, f"{teer_val:.1f}")
    st.caption(f"Mean relative |Z| error: **{r['rel_final']:.2%}**")
    if r.get("ci95") is not None:
        lo95, hi95 = r["ci95"]
        if area_cm2 > 0:
            lo95, hi95 = lo95 * area_cm2, hi95 * area_cm2
        ci_str = f"95% CI: [{lo95:.0f}, {hi95:.0f}]"
        ci_str += " Ω·cm²" if area_cm2 > 0 else " Ω"
        if r.get("sigma_ln", 0) > 0.25:
            ci_str += " ⚠️ weak identifiability"
        st.caption(ci_str)
    elif "polish_hist" in r:
        st.caption("CI: use polish mode (or computation failed)")
    if r.get("kk") is not None:
        kk_str = f"lin-KK residual: {r['kk']*100:.1f}%"
        if r["kk"] > 0.05:
            kk_str += " ⚠️ drift/nonlinearity — trim band or re-measure"
        elif r["kk"] > 0.02:
            kk_str += " (caution)"
        st.caption(kk_str)
    if "polish_hist" in r:
        fl = go.Figure(go.Scatter(y=r["polish_hist"], mode="lines+markers",
                                  line=dict(color="blue")))
        fl.update_layout(yaxis_type="log", height=220, template="plotly_white",
                         xaxis_title="iteration (0 = init)", yaxis_title="loss",
                         margin=dict(l=40, r=20, t=20, b=30))
        st.plotly_chart(fl, use_container_width=True)
with c2:
    tbl = {"Parameter": PARAM_NAMES, "Final": [f"{pf.get(k, 0):.4e}" for k in PARAM_NAMES]}
    if params_instant is not None:
        tbl["Instant"] = [f"{params_instant.get(k, 0):.4e}" for k in PARAM_NAMES]
    if "L" in pf:
        tbl["Parameter"] = PARAM_NAMES + ["L (H)"]
        tbl["Final"] = tbl["Final"] + [f"{pf['L']:.4e}"]
        if params_instant is not None:
            tbl["Instant"] = tbl["Instant"] + ["—"]
    st.dataframe(pd.DataFrame(tbl), hide_index=True, use_container_width=True)

# ---- exports ----
st.subheader("Export")
e1, e2, e3 = st.columns(3)
e1.download_button("Summary .csv", pd.DataFrame(rows).to_csv(index=False),
                   "teer_batch_summary.csv", "text/csv")
payload = {r["name"]: {
    "area_cm2": area_cm2,
    "params_final": r["params_final"],
    "params_instant": ({k: float(v.item()) for k, v in
                        decode_params_batch(r["raw_instant"].unsqueeze(0)).items()}
                       if r.get("raw_instant") is not None else None),
    "TEER_Ohm_cm2": (r["params_final"]["R_TEER"] * area_cm2 if area_cm2 > 0 else None),
    "rel_err_final": r["rel_final"],
    "ci95": ({"lo": r["ci95"][0], "hi": r["ci95"][1], "sigma_ln": r["sigma_ln"]}
             if r.get("ci95") is not None else None),
    "kk_residual": r.get("kk"),
} for r in results}
e2.download_button("All params .json", json.dumps(payload, indent=2, default=str),
                   "teer_batch_params.json", "application/json")
buf = io.BytesIO()
pickle.dump([{k: (v.numpy() if torch.is_tensor(v) else v) for k, v in r.items()
              if k not in ("Z_final", "Z_instant")} for r in results], buf)
e3.download_button("Full solution .pkl", buf.getvalue(),
                   "teer_batch_solution.pkl", "application/octet-stream")
