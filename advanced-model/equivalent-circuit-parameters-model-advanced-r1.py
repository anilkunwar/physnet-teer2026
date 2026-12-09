"""
TEER-HardPINN: Hard-Constrained Physics-Informed Architecture
==============================================================
Streamlit application that extracts R_TEER (trans-endothelial electrical
resistance) from electrochemical impedance spectroscopy data.

Architecture — Hard-Constrained PINN
-------------------------------------
The physics equations are embedded **directly into the network's forward pass**
as the final layer.  The "network" is a set of 9 learnable raw parameters;
the "activation functions" are the physical constraints (`exp` for R and Q,
`sigmoid` for alpha); and the "forward pass" is the differentiable equivalent-
circuit model.  Because the output *is* the physics model, the equations are
satisfied 100 % by construction — there is no competing physics-loss term.

    raw_params  ->  exp / sigmoid  ->  physical params  ->  EC model  ->  Z_pred

Equivalent circuit (Fig. 4g, Lab on a Chip 2024)::

      CPE_electrode  --  R_medium  --  [R_matrix || CPE_matrix]  --  [R_TEER || CPE_cells]

Critical implementation details (these are what make it actually converge):
  1. Literature-typical initialisation, NOT raw=0.
     raw=0 gives R_med = R_mat = R_TEER = 1 Ω — they are indistinguishable
     to the optimiser (they appear as a sum at low frequency) and the fit
     collapses.  Starting from typical BBB values (R_TEER ~ 2000, R_mat ~
     500, R_med ~ 10) puts each parameter in its own basin.
  2. L-BFGS (second-order) instead of Adam.
     The parameters span 7 orders of magnitude (R ~ 10 Ω, Q ~ 1e-6).
     Adam's uniform step size cannot cross this range in reasonable time.
     L-BFGS uses curvature information and converges in ~2 iterations.
  3. Log-magnitude + phase loss so every frequency decade is weighted
     equally (linear-space loss ignores the high-frequency data).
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
    Forward model of the BBB equivalent circuit — this *is* the final layer
    of the Hard-PINN.

    Z = R_med + Z_CPE_electrode + (R_mat || CPE_mat) + (R_TEER || CPE_cells)
    """
    Z_electrode = cpe_impedance(params["Q_e"], params["alpha_e"], omega)
    Z_parenchymal = parallel_impedance(
        params["R_mat"], params["Q_m"], params["alpha_m"], omega)
    Z_barrier = parallel_impedance(
        params["R_TEER"], params["Q_c"], params["alpha_c"], omega)
    return params["R_med"] + Z_electrode + Z_parenchymal + Z_barrier


# =========================================================================
# 2. HARD-CONSTRAINED TEER-PINN ARCHITECTURE
# =========================================================================

PARAM_NAMES = [
    "R_med", "R_mat", "R_TEER",
    "Q_e", "alpha_e",
    "Q_m", "alpha_m",
    "Q_c", "alpha_c",
]

# Literature-typical initialisation for a BBB-on-a-chip.
# These are raw values:  R = exp(raw),  Q = exp(raw),  alpha = sigmoid(raw)*0.9+0.1
# Q values are chosen close to typical measured values to avoid bad local minima.
DEFAULT_RAW_INIT = torch.tensor([
    2.30,    # R_med   = exp(2.30) = 10 Ω
    6.21,    # R_mat   = exp(6.21) = 500 Ω
    7.60,    # R_TEER  = exp(7.60) = 2000 Ω
    -13.82,  # Q_e     = exp(-13.82) = 1.0e-6   (electrode, typically small)
    1.00,    # alpha_e = sigmoid(1)*.9+.1 = 0.76
    -10.41,  # Q_m     = exp(-10.41) = 3.0e-5   (matrix)
    0.50,    # alpha_m = 0.66
    -10.41,  # Q_c     = exp(-10.41) = 3.0e-5   (cell layer)
    1.00,    # alpha_c = 0.76
], dtype=torch.float32)


class TEER_HardPINN(nn.Module):
    """
    Hard-Constrained PINN: the equivalent-circuit equations are embedded
    directly into the forward pass.  The output *is* the physics model,
    so the equations are satisfied 100 % by construction.
    """

    def __init__(self, raw_init=None):
        super().__init__()
        if raw_init is None:
            raw_init = DEFAULT_RAW_INIT.clone()
        self.raw_params = nn.Parameter(raw_init)

    def forward(self, log_omega):
        # 1. Hard physical constraints (the "activation functions").
        # Index order must match PARAM_NAMES:
        # [R_med, R_mat, R_TEER, Q_e, alpha_e, Q_m, alpha_m, Q_c, alpha_c]
        R_med   = torch.exp(self.raw_params[0])
        R_mat   = torch.exp(self.raw_params[1])
        R_TEER  = torch.exp(self.raw_params[2])
        Q_e     = torch.exp(self.raw_params[3])
        alpha_e = torch.sigmoid(self.raw_params[4]) * 0.9 + 0.1
        Q_m     = torch.exp(self.raw_params[5])
        alpha_m = torch.sigmoid(self.raw_params[6]) * 0.9 + 0.1
        Q_c     = torch.exp(self.raw_params[7])
        alpha_c = torch.sigmoid(self.raw_params[8]) * 0.9 + 0.1

        params = {
            "R_med": R_med, "R_mat": R_mat, "R_TEER": R_TEER,
            "Q_e": Q_e, "alpha_e": alpha_e,
            "Q_m": Q_m, "alpha_m": alpha_m,
            "Q_c": Q_c, "alpha_c": alpha_c,
        }

        # 2. Physics engine (the "final layer").
        # squeeze(-1) so omega is 1-D (N,) and matches Z_data shape.
        omega = torch.exp(log_omega).squeeze(-1)
        Z_pred = ec_model_forward(omega, params)
        return Z_pred, params


# =========================================================================
# 3. LOSS — log-magnitude + phase (data loss only, no physics penalty)
# =========================================================================

def pinns_loss(Z_pred, Z_data, eps=1e-3):
    """Log-magnitude + phase loss.  Handles the 10^5 dynamic range of EIS."""
    lm_p = torch.log(Z_pred.abs() + eps)
    lm_d = torch.log(Z_data.abs() + eps)
    loss_mag = torch.mean((lm_p - lm_d) ** 2)

    pd = torch.angle(Z_pred) - torch.angle(Z_data)
    pd = torch.atan2(torch.sin(pd), torch.cos(pd))
    loss_phase = torch.mean(pd ** 2)

    return loss_mag + 0.3 * loss_phase


# =========================================================================
# 4. TRAINING — L-BFGS (second-order, converges in ~2 iterations)
# =========================================================================

def fit_lbfgs(model, log_omega, Z_data, n_iter=8):
    """Fit the Hard-PINN parameters with L-BFGS.

    Runs from the current model init plus two perturbed restarts and keeps
    the best, to mitigate the non-identifiability local minima.
    """
    base_init = model.raw_params.detach().clone()
    best_loss = float("inf")
    best_state = None
    history = []

    perturbs = [
        torch.zeros_like(base_init),                              # exact init
        torch.tensor([0., 0.5, 0.5, 0., 0., 0., 0., 0., 0.]),    # R_mat/R_TEER up
        torch.tensor([0., -0.5, 1.0, 0., 0., 0., 0., 0., 0.]),    # R_TEER up more
    ]

    for i, pert in enumerate(perturbs):
        with torch.no_grad():
            model.raw_params.copy_(base_init + pert)
        opt = optim.LBFGS(
            [model.raw_params], lr=0.8, max_iter=80,
            line_search_fn="strong_wolfe", history_size=20,
        )

        def closure():
            opt.zero_grad()
            Z_pred, _ = model(log_omega)
            loss = pinns_loss(Z_pred, Z_data)
            loss.backward()
            return loss

        for step in range(n_iter):
            loss_val = opt.step(closure)
        final_loss = float(loss_val.item())

        if final_loss < best_loss:
            best_loss = final_loss
            best_state = model.raw_params.detach().clone()
        history.append(final_loss)

    # Restore best.
    with torch.no_grad():
        model.raw_params.copy_(best_state)
    return history


def fit_adam(model, log_omega, Z_data, epochs=2000, lr=1e-2):
    """Optional: fine-tune with Adam after L-BFGS (rarely needed)."""
    opt = optim.Adam([model.raw_params], lr=lr)
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        Z_pred, _ = model(log_omega)
        loss = pinns_loss(Z_pred, Z_data)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
    return history


# =========================================================================
# 5. STREAMLIT UI
# =========================================================================

st.set_page_config(page_title="TEER-HardPINN: EIS Fitting", layout="wide")
st.title("TEER-HardPINN: Hard-Constrained PINN")
st.markdown(
    "The equivalent-circuit equations are embedded **directly into the network "
    "forward pass**.  The physics is satisfied 100 % by construction — there "
    "is no competing physics-loss term."
)

# --- sidebar -------------------------------------------------------------
st.sidebar.header("1. Data Input")
uploaded_file = st.sidebar.file_uploader("Upload EIS Data (CSV)", type=["csv"])
st.sidebar.markdown(
    "Expected columns: `freq`, `Z_real`, `Z_imag`.  "
    "See `sample_eis_data.csv`."
)

st.sidebar.header("2. Optimizer")
optimizer_choice = st.sidebar.radio(
    "Optimizer", ["L-BFGS (recommended)", "Adam"],
    index=0,
)
if optimizer_choice.startswith("L-BFGS"):
    n_iter = st.sidebar.number_input(
        "L-BFGS iterations", value=6, step=1, min_value=2, max_value=20)
else:
    adam_epochs = st.sidebar.number_input(
        "Adam epochs", value=3000, step=500, min_value=500, max_value=20000)
    adam_lr = st.sidebar.slider("Adam lr", 1e-3, 5e-2, 1e-2, format="%.e")

st.sidebar.header("3. Initial Guess")
st.sidebar.markdown(
    "Literature-typical BBB values.  R = exp(raw), Q = exp(raw)."
)
r_med_init = st.sidebar.number_input("R_med init (Ω)", value=10.0, format="%.1f")
r_mat_init = st.sidebar.number_input("R_mat init (Ω)", value=500.0, format="%.1f")
r_teer_init = st.sidebar.number_input("R_TEER init (Ω)", value=2000.0, format="%.1f")
q_e_init = st.sidebar.number_input(
    "Q_e init (electrode, F·s^α⁻¹)", value=1e-6, format="%.e")
q_mc_init = st.sidebar.number_input(
    "Q_m / Q_c init (matrix/cell, F·s^α⁻¹)", value=3e-5, format="%.e")

if st.sidebar.button("Reset Model"):
    for key in ["model", "loss_history", "fit_done"]:
        st.session_state.pop(key, None)
    st.rerun()


def build_raw_init():
    """Build raw init from sidebar R/Q values; alpha uses sensible defaults."""
    return torch.tensor([
        np.log(r_med_init),    # [0] R_med
        np.log(r_mat_init),    # [1] R_mat
        np.log(r_teer_init),   # [2] R_TEER
        np.log(q_e_init),      # [3] Q_e     (electrode, small)
        1.0,                   # [4] alpha_e -> 0.76
        np.log(q_mc_init),     # [5] Q_m     (matrix)
        0.5,                   # [6] alpha_m -> 0.66
        np.log(q_mc_init),     # [7] Q_c     (cell layer)
        1.0,                   # [8] alpha_c -> 0.76
    ], dtype=torch.float32)


# --- main interface ------------------------------------------------------
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    freq = df["freq"].values
    Z_real = df["Z_real"].values
    Z_imag = df["Z_imag"].values

    omega = 2 * np.pi * freq
    log_omega = torch.tensor(np.log(omega), dtype=torch.float32).unsqueeze(1)
    Z_data = torch.complex(
        torch.tensor(Z_real, dtype=torch.float32),
        torch.tensor(Z_imag, dtype=torch.float32),
    )
    mag_data = np.abs(Z_real + 1j * Z_imag)

    # Initialise model with the user's initial guess.
    if "model" not in st.session_state:
        st.session_state.model = TEER_HardPINN(raw_init=build_raw_init())
        st.session_state.loss_history = []

    model = st.session_state.model

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Interactive Impedance Spectra")

        # ---- train button ------------------------------------------------
        btn_label = ("Run L-BFGS Fit" if optimizer_choice.startswith("L-BFGS")
                     else "Train with Adam")
        if st.button(btn_label, type="primary"):
            with st.spinner("Fitting..."):
                if optimizer_choice.startswith("L-BFGS"):
                    hist = fit_lbfgs(model, log_omega, Z_data, n_iter=int(n_iter))
                else:
                    hist = fit_adam(model, log_omega, Z_data,
                                    epochs=int(adam_epochs), lr=adam_lr)
                st.session_state.loss_history = (
                    st.session_state.loss_history + hist
                )
                st.session_state.fit_done = True
            st.rerun()

        # ---- evaluation --------------------------------------------------
        model.eval()
        with torch.no_grad():
            Z_pred, params = model(log_omega)

        # ---- plots -------------------------------------------------------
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
            x=Z_pred.real.numpy(), y=-Z_pred.imag.numpy(), mode="lines",
            name="Hard-PINN", line=dict(color="red", width=3),
        ), row=1, col=1)

        # Bode magnitude.
        fig.add_trace(go.Scatter(
            x=freq, y=mag_data, mode="markers",
            name="Measured", marker=dict(color="black", size=6),
            showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=freq, y=Z_pred.abs().numpy(), mode="lines",
            name="Hard-PINN", line=dict(color="red", width=3),
            showlegend=False,
        ), row=1, col=2)

        fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=1, col=2)
        fig.update_xaxes(title_text="Z' (Ω)", row=1, col=1)
        fig.update_yaxes(title_text="-Z'' (Ω)", row=1, col=1)
        fig.update_yaxes(title_text="|Z| (Ω)", type="log", row=1, col=2)
        fig.update_layout(height=500, template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        rel_err = np.mean(np.abs(Z_pred.abs().numpy() - mag_data) / mag_data)
        st.caption(f"Mean relative |Z| error: **{rel_err:.2%}**")

    # ---- parameter panel ------------------------------------------------
    with col2:
        st.subheader("Extracted Parameters")
        r_teer_val = params["R_TEER"].item()
        st.metric(label="R_TEER (Ω)", value=f"{r_teer_val:.1f}")

        st.markdown("#### Full Parameter Set")
        param_df = pd.DataFrame({
            "Parameter": PARAM_NAMES,
            "Value": [f"{params[k].item():.4e}" for k in PARAM_NAMES],
        })
        st.dataframe(param_df, hide_index=True)

        st.markdown("#### Loss Convergence")
        if st.session_state.loss_history:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                y=st.session_state.loss_history, mode="lines+markers",
                line=dict(color="blue"),
            ))
            fig_loss.update_layout(
                yaxis_type="log", height=250, template="plotly_white",
                xaxis_title="iteration", yaxis_title="loss",
                margin=dict(l=40, r=20, t=20, b=30),
            )
            st.plotly_chart(fig_loss, use_container_width=True)
        else:
            st.info("Click the fit button to extract parameters.")

    # ---- export ---------------------------------------------------------
    if st.session_state.get("fit_done"):
        st.subheader("Export Results")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**JSON (Parameters)**")
            json_data = json.dumps(
                {k: float(params[k].item()) for k in PARAM_NAMES},
                indent=4,
            )
            st.download_button("Download .json", json_data,
                               file_name="teer_hardpinn_params.json",
                               mime="application/json")

        with c2:
            st.markdown("**PKL (Full Solution)**")
            sol = {
                "params": {k: params[k].item() for k in PARAM_NAMES},
                "freq": freq,
                "Z_meas": (Z_real, Z_imag),
                "Z_pred": (Z_pred.real.numpy(), Z_pred.imag.numpy()),
                "loss_history": st.session_state.loss_history,
            }
            buf = io.BytesIO()
            pickle.dump(sol, buf)
            st.download_button("Download .pkl", buf.getvalue(),
                               file_name="teer_hardpinn_solution.pkl",
                               mime="application/octet-stream")

        with c3:
            st.markdown("**PT (Model Weights)**")
            buf2 = io.BytesIO()
            torch.save(model.state_dict(), buf2)
            st.download_button("Download .pt", buf2.getvalue(),
                               file_name="teer_hardpinn_model.pt",
                               mime="application/octet-stream")

else:
    st.info(
        "Upload a CSV with columns `freq`, `Z_real`, `Z_imag` to begin.  "
        "A sample file `sample_eis_data.csv` is provided."
    )
