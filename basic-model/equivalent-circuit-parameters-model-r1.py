"""
TEER-PINNs: EIS Equivalent-Circuit Fitting for BBB-on-a-Chip
=============================================================
Streamlit application that extracts R_TEER (trans-endothelial electrical
resistance) from electrochemical impedance spectroscopy data using a
two-stage physics-informed approach:

  Stage 1 — Neural-network interpolation.
      A small MLP (3 x 128, SiLU) is trained in log-magnitude + phase space
      to produce a smooth, differentiable interpolant of the measured
      spectrum.  This gives continuous Nyquist/Bode curves for visualisation.

  Stage 2 — Equivalent-circuit parameter extraction (L-BFGS).
      The nine physical parameters of the BBB equivalent circuit
      (Fig. 4g, Lab on a Chip 2024) are recovered by minimising the
      log-magnitude + phase residual between the circuit model and the data.
      L-BFGS (second-order, quasi-Newton) converges in a few iterations
      and is far more reliable than first-order Adam for this stiff problem.

Equivalent circuit::

      CPE_electrode  --  R_medium  --  [R_matrix || CPE_matrix]  --  [R_TEER || CPE_cells]

Why not joint PINN optimisation?
    The original PINN code (single Adam optimiser, relative-error loss, Q
    init = -11) correctly identified the scale problem but could not converge
    because:
      (a) the NN output starts near 0 and cannot reach ~140 kΩ in reasonable
          time with relative-error gradients (~1/Z ~ 1e-5);
      (b) the physics parameters span 7 orders of magnitude (R ~ 10 Ω,
          Q ~ 1e-6), and Adam's per-parameter step size is too uniform.
    Log-parameterisation (R = exp(R_log), Q = exp(Q_log)) plus L-BFGS solves
    both issues: gradients are O(1) and second-order curvature information
    handles the stiffness.
"""

import io
import json
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from plotly.subplots import make_subplots

# =========================================================================
# 1. PHYSICS & EQUIVALENT CIRCUIT MODEL
# =========================================================================

def cpe_impedance(Q, alpha, omega):
    """Constant Phase Element:  Z_CPE = 1 / (Q * (jw)^alpha)."""
    omega_safe = torch.clamp(omega, min=1e-10)
    jw_alpha = torch.pow(
        torch.complex(torch.zeros_like(omega_safe), omega_safe), alpha
    )
    return 1.0 / (Q * jw_alpha)


def parallel_impedance(R, Q, alpha, omega):
    """R in parallel with a CPE."""
    Z_cpe = cpe_impedance(Q, alpha, omega)
    return (R * Z_cpe) / (R + Z_cpe)


def ec_model_forward(omega, params):
    """
    Forward model of the BBB equivalent circuit.
    Z = R_med + Z_CPE_electrode + (R_mat || CPE_mat) + (R_TEER || CPE_cells)
    """
    Z_electrode = cpe_impedance(params["Q_e"], params["alpha_e"], omega)
    Z_parenchymal = parallel_impedance(
        params["R_mat"], params["Q_m"], params["alpha_m"], omega)
    Z_barrier = parallel_impedance(
        params["R_TEER"], params["Q_c"], params["alpha_c"], omega)
    return params["R_med"] + Z_electrode + Z_parenchymal + Z_barrier


# ---- log-parameterised raw -> physical mapping --------------------------
PARAM_NAMES = [
    "R_med", "R_mat", "R_TEER",
    "Q_e", "alpha_e",
    "Q_m", "alpha_m",
    "Q_c", "alpha_c",
]


def raw_to_phys(raw):
    """Convert a 9-element raw tensor to a physical parameter dict.

    R values are exp-parameterised so they span many decades.
    Q values are exp-parameterised (typically 1e-8 to 1e-3).
    alpha values are squeezed into (0.1, 1.0) via sigmoid * 0.9 + 0.1.
    """
    return {
        "R_med":   torch.exp(raw[0]),
        "R_mat":   torch.exp(raw[1]),
        "R_TEER":  torch.exp(raw[2]),
        "Q_e":     torch.exp(raw[3]),
        "alpha_e": torch.sigmoid(raw[4]) * 0.9 + 0.1,
        "Q_m":     torch.exp(raw[5]),
        "alpha_m": torch.sigmoid(raw[6]) * 0.9 + 0.1,
        "Q_c":     torch.exp(raw[7]),
        "alpha_c": torch.sigmoid(raw[8]) * 0.9 + 0.1,
    }


def phys_to_raw(params):
    """Inverse of raw_to_phys (for display / re-initialisation)."""
    import math
    return {
        "R_med":   math.log(params["R_med"]),
        "R_mat":   math.log(params["R_mat"]),
        "R_TEER":  math.log(params["R_TEER"]),
        "Q_e":     math.log(params["Q_e"]),
        "alpha_e": _inv_squeeze(params["alpha_e"]),
        "Q_m":     math.log(params["Q_m"]),
        "alpha_m": _inv_squeeze(params["alpha_m"]),
        "Q_c":     math.log(params["Q_c"]),
        "alpha_c": _inv_squeeze(params["alpha_c"]),
    }


def _inv_squeeze(a):
    """Inverse of sigmoid(x)*0.9 + 0.1."""
    import math
    a = min(max(a, 0.101), 0.999)
    return math.log((a - 0.1) / (1.0 - a))


# =========================================================================
# 2. NEURAL NETWORK INTERPOLANT
# =========================================================================

class ImpedanceNN(nn.Module):
    """Small MLP that maps log(omega) -> (Z_real, Z_imag)."""

    def __init__(self, hidden=128, depth=3):
        super().__init__()
        layers = [nn.Linear(1, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers += [nn.Linear(hidden, 2)]
        self.net = nn.Sequential(*layers)

    def forward(self, log_omega):
        return self.net(log_omega)


# =========================================================================
# 3. LOSS FUNCTIONS
# =========================================================================

def nn_log_loss(pred, target, eps=1e-3):
    """Log-magnitude + phase loss for the NN interpolant."""
    lm_p = torch.log(pred.abs() + eps)
    lm_t = torch.log(target.abs() + eps)
    loss_mag = torch.mean((lm_p - lm_t) ** 2)

    pd = torch.angle(pred) - torch.angle(target)
    pd = torch.atan2(torch.sin(pd), torch.cos(pd))   # unwrap to [-pi, pi]
    loss_phase = torch.mean(pd ** 2)

    return loss_mag + 0.3 * loss_phase


def ec_log_loss(raw, omega, Z_data, eps=1e-3):
    """Log-magnitude + phase loss for the equivalent-circuit model."""
    params = raw_to_phys(raw)
    Z_ec = ec_model_forward(omega, params)

    lm_ec = torch.log(torch.abs(Z_ec) + eps)
    lm_d = torch.log(torch.abs(Z_data) + eps)
    loss_mag = torch.mean((lm_ec - lm_d) ** 2)

    pd = torch.angle(Z_ec) - torch.angle(Z_data)
    pd = torch.atan2(torch.sin(pd), torch.cos(pd))
    loss_phase = torch.mean(pd ** 2)

    return loss_mag + 0.3 * loss_phase, params


# =========================================================================
# 4. TRAINING ROUTINES
# =========================================================================

@st.cache_data(hash_funcs={})
def _to_tensors(freq, Z_real, Z_imag):
    """Convert numpy arrays to torch tensors (cached per upload)."""
    omega = 2 * np.pi * freq
    omega_t = torch.tensor(omega, dtype=torch.float32)
    log_omega = torch.log(omega_t).unsqueeze(1)
    Z_data = torch.complex(
        torch.tensor(Z_real, dtype=torch.float32),
        torch.tensor(Z_imag, dtype=torch.float32),
    )
    return omega_t, log_omega, Z_data


def train_nn(log_omega, Z_data, epochs=3000, lr=3e-3, progress_cb=None):
    """Train the impedance NN interpolant in log-space."""
    model = ImpedanceNN()
    opt = optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        opt.zero_grad()
        out = model(log_omega)
        pred = torch.complex(out[:, 0], out[:, 1])
        loss = nn_log_loss(pred, Z_data)
        loss.backward()
        opt.step()
        if progress_cb and (epoch + 1) % max(1, epochs // 20) == 0:
            progress_cb(epoch + 1, epochs, loss.item())
    return model


def fit_ec_lbfgs(omega_t, Z_data, raw_init, n_iter=8):
    """Fit EC parameters with L-BFGS.  Returns (raw_tensor, loss_history)."""
    raw = nn.Parameter(raw_init.clone())
    opt = optim.LBFGS(
        [raw], lr=0.8, max_iter=80,
        line_search_fn="strong_wolfe", history_size=20,
    )
    history = []

    def closure():
        opt.zero_grad()
        loss, _ = ec_log_loss(raw, omega_t, Z_data)
        loss.backward()
        return loss

    for step in range(n_iter):
        loss_val = opt.step(closure)
        history.append(float(loss_val.item()))

    return raw.detach(), history


# =========================================================================
# 5. STREAMLIT UI
# =========================================================================

st.set_page_config(page_title="TEER-PINNs: EIS Fitting", layout="wide")
st.title("TEER-PINNs: EIS Equivalent-Circuit Fitting")
st.markdown(
    "Extract **R_TEER** from BBB-on-a-chip impedance spectra using "
    "neural-network interpolation + L-BFGS physics fitting."
)

# --- sidebar -------------------------------------------------------------
st.sidebar.header("1. Data Input")
uploaded_file = st.sidebar.file_uploader("Upload EIS Data (CSV)", type=["csv"])
st.sidebar.markdown(
    "Expected columns: `freq`, `Z_real`, `Z_imag`.  "
    "See `sample_eis_data.csv` for format."
)

st.sidebar.header("2. Neural Network")
nn_epochs = st.sidebar.number_input(
    "NN epochs", value=4000, step=500, min_value=500, max_value=15000)
nn_lr = st.sidebar.slider("NN learning rate", 1e-4, 1e-2, 5e-3, format="%.e")

st.sidebar.header("3. EC Fitting (L-BFGS)")
lbfgs_iter = st.sidebar.number_input(
    "L-BFGS iterations", value=6, step=1, min_value=2, max_value=20)

st.sidebar.header("4. Initial Guess (literature)")
r_med_init = st.sidebar.number_input("R_med init (Ω)", value=10.0, format="%.1f")
r_mat_init = st.sidebar.number_input("R_mat init (Ω)", value=500.0, format="%.1f")
r_teer_init = st.sidebar.number_input("R_TEER init (Ω)", value=2000.0, format="%.1f")
q_init = st.sidebar.number_input("Q init (F·s^α⁻¹)", value=1e-5, format="%.e")

if st.sidebar.button("Reset Everything"):
    for key in ["nn_model", "ec_raw", "nn_loss", "ec_loss_hist", "fit_done"]:
        st.session_state.pop(key, None)
    st.rerun()

# --- main interface ------------------------------------------------------
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    freq = df["freq"].values
    Z_real = df["Z_real"].values
    Z_imag = df["Z_imag"].values
    omega_t, log_omega, Z_data = _to_tensors(freq, Z_real, Z_imag)
    mag_data = np.abs(Z_real + 1j * Z_imag)

    col1, col2 = st.columns([2, 1])

    # ---- Stage 1: NN interpolation -------------------------------------
    with col1:
        st.subheader("Interactive Impedance Spectra")

        if "nn_model" not in st.session_state:
            with st.spinner("Training neural-network interpolant..."):
                bar = st.progress(0.0)

                def cb(ep, total, loss):
                    bar.progress(ep / total)

                st.session_state.nn_model = train_nn(
                    log_omega, Z_data, epochs=int(nn_epochs), lr=nn_lr,
                    progress_cb=cb,
                )
                bar.empty()
                st.session_state.nn_loss = True
            st.rerun()

        nn_model = st.session_state.nn_model

        # ---- Stage 2: EC fitting ---------------------------------------
        if st.button("Fit Equivalent Circuit (L-BFGS)", type="primary"):
            with st.spinner("Running L-BFGS..."):
                raw_init = torch.tensor([
                    np.log(r_med_init),
                    np.log(r_mat_init),
                    np.log(r_teer_init),
                    np.log(q_init),
                    1.0,             # alpha_e -> 0.76
                    np.log(q_init),
                    0.5,             # alpha_m -> 0.66
                    np.log(q_init),
                    1.0,             # alpha_c -> 0.76
                ], dtype=torch.float32)
                raw, hist = fit_ec_lbfgs(omega_t, Z_data, raw_init,
                                         n_iter=int(lbfgs_iter))
                st.session_state.ec_raw = raw
                st.session_state.ec_loss_hist = hist
                st.session_state.fit_done = True
            st.rerun()

        # ---- evaluation -------------------------------------------------
        nn_model.eval()
        with torch.no_grad():
            out = nn_model(log_omega)
            Z_nn = torch.complex(out[:, 0], out[:, 1])

            if "ec_raw" in st.session_state:
                ec_params = raw_to_phys(st.session_state.ec_raw)
                Z_ec = ec_model_forward(omega_t, ec_params)
            else:
                ec_params = None
                Z_ec = None

        # ---- plots ------------------------------------------------------
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Nyquist Plot", "Bode Plot (Magnitude)"),
        )

        # Nyquist.
        fig.add_trace(go.Scatter(
            x=Z_real, y=-Z_imag, mode="markers",
            name="Measured", marker=dict(color="black", size=6),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=Z_nn.real.numpy(), y=-Z_nn.imag.numpy(), mode="lines",
            name="NN Interpolant", line=dict(color="red", width=3),
        ), row=1, col=1)
        if Z_ec is not None:
            fig.add_trace(go.Scatter(
                x=Z_ec.real.numpy(), y=-Z_ec.imag.numpy(), mode="lines",
                name="EC Fit", line=dict(color="blue", dash="dash", width=2),
            ), row=1, col=1)

        # Bode magnitude.
        fig.add_trace(go.Scatter(
            x=freq, y=mag_data, mode="markers",
            name="Measured", marker=dict(color="black", size=6),
            showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=freq, y=Z_nn.abs().numpy(), mode="lines",
            name="NN Interpolant", line=dict(color="red", width=3),
            showlegend=False,
        ), row=1, col=2)
        if Z_ec is not None:
            fig.add_trace(go.Scatter(
                x=freq, y=Z_ec.abs().numpy(), mode="lines",
                name="EC Fit", line=dict(color="blue", dash="dash", width=2),
                showlegend=False,
            ), row=1, col=2)

        fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=1, col=2)
        fig.update_xaxes(title_text="Z' (Ω)", row=1, col=1)
        fig.update_yaxes(title_text="-Z'' (Ω)", row=1, col=1)
        fig.update_yaxes(title_text="|Z| (Ω)", type="log", row=1, col=2)
        fig.update_layout(height=500, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        # ---- fit quality ------------------------------------------------
        rel_nn = np.mean(np.abs(Z_nn.abs().numpy() - mag_data) / mag_data)
        st.caption(f"NN interpolant mean relative |Z| error: **{rel_nn:.2%}**")
        if Z_ec is not None:
            rel_ec = np.mean(np.abs(Z_ec.abs().numpy() - mag_data) / mag_data)
            st.caption(f"EC model mean relative |Z| error: **{rel_ec:.2%}**")

    # ---- parameter panel ------------------------------------------------
    with col2:
        st.subheader("Extracted Parameters")

        if ec_params is not None:
            r_teer_val = ec_params["R_TEER"].item()
            st.metric(label="R_TEER (Ω)", value=f"{r_teer_val:.1f}")

            st.markdown("#### Full Parameter Set")
            param_df = pd.DataFrame({
                "Parameter": PARAM_NAMES,
                "Value": [f"{ec_params[k].item():.4e}" for k in PARAM_NAMES],
            })
            st.dataframe(param_df, hide_index=True)

            # L-BFGS convergence.
            st.markdown("#### L-BFGS Convergence")
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                y=st.session_state.ec_loss_hist, mode="lines+markers",
                line=dict(color="blue"),
            ))
            fig_loss.update_layout(
                yaxis_type="log", height=250, template="plotly_white",
                xaxis_title="iteration", yaxis_title="loss",
                margin=dict(l=40, r=20, t=20, b=30),
            )
            st.plotly_chart(fig_loss, use_container_width=True)
        else:
            st.info("Click **Fit Equivalent Circuit** to extract parameters.")

    # ---- export ---------------------------------------------------------
    if ec_params is not None:
        st.subheader("Export Results")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**JSON (Parameters)**")
            json_data = json.dumps(
                {k: float(ec_params[k].item()) for k in PARAM_NAMES},
                indent=4,
            )
            st.download_button("Download .json", json_data,
                               file_name="teer_params.json",
                               mime="application/json")

        with c2:
            st.markdown("**PKL (Full Solution)**")
            sol = {
                "params": {k: ec_params[k].item() for k in PARAM_NAMES},
                "freq": freq,
                "Z_meas": (Z_real, Z_imag),
                "Z_nn": (Z_nn.real.numpy(), Z_nn.imag.numpy()),
                "Z_ec": (Z_ec.real.numpy(), Z_ec.imag.numpy()),
                "ec_loss": st.session_state.ec_loss_hist,
            }
            buf = io.BytesIO()
            pickle.dump(sol, buf)
            st.download_button("Download .pkl", buf.getvalue(),
                               file_name="teer_solution.pkl",
                               mime="application/octet-stream")

        with c3:
            st.markdown("**PT (NN Weights)**")
            buf2 = io.BytesIO()
            torch.save(nn_model.state_dict(), buf2)
            st.download_button("Download .pt", buf2.getvalue(),
                               file_name="nn_interpolant.pt",
                               mime="application/octet-stream")

else:
    st.info(
        "Upload a CSV with columns `freq`, `Z_real`, `Z_imag` to begin.  "
        "A sample file `sample_eis_data.csv` is provided."
    )
