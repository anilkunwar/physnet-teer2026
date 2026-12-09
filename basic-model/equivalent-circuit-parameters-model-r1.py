import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import pickle
import io

# ==========================================
# 1. PHYSICS & EQUIVALENT CIRCUIT MODEL
# ==========================================
def cpe_impedance(Q, alpha, omega):
    """Calculates impedance of a Constant Phase Element: 1 / (Q * (jw)^alpha)"""
    # Add a small epsilon to omega to prevent log/zero issues at exactly 0 Hz
    omega_safe = torch.clamp(omega, min=1e-10)
    jw_alpha = torch.pow(torch.complex(torch.zeros_like(omega_safe), omega_safe), alpha)
    return 1.0 / (Q * jw_alpha)

def parallel_impedance(R, Q, alpha, omega):
    """Calculates parallel combination of R and CPE"""
    Z_cpe = cpe_impedance(Q, alpha, omega)
    return (R * Z_cpe) / (R + Z_cpe)

def ec_model_forward(omega, params):
    """
    Forward model of the BBB Equivalent Circuit (Fig 4g, 2024 Lab on a Chip)
    Z = R_med + Z_CPE_electrode + (R_mat || CPE_mat) + (R_TEER || CPE_cells)
    """
    R_med, R_mat, R_TEER = params['R_med'], params['R_mat'], params['R_TEER']
    Q_e, alpha_e = params['Q_e'], params['alpha_e']
    Q_m, alpha_m = params['Q_m'], params['alpha_m']
    Q_c, alpha_c = params['Q_c'], params['alpha_c']
    
    Z_electrode = cpe_impedance(Q_e, alpha_e, omega)
    Z_parenchymal = parallel_impedance(R_mat, Q_m, alpha_m, omega)
    Z_barrier = parallel_impedance(R_TEER, Q_c, alpha_c, omega)
    
    return R_med + Z_electrode + Z_parenchymal + Z_barrier

# ==========================================
# 2. TEER-PINN ARCHITECTURE
# ==========================================
class TEER_PINN(nn.Module):
    def __init__(self):
        super().__init__()
        # Neural Network for continuous impedance interpolation
        self.net = nn.Sequential(
            nn.Linear(1, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, 2) # Outputs Z_real, Z_imag
        )
        
        # Learnable Physical Parameters (The "Inverse" part)
        self.params = nn.ParameterDict({
            'R_med': nn.Parameter(torch.tensor(1.0)),
            'R_mat': nn.Parameter(torch.tensor(1.0)),
            'R_TEER': nn.Parameter(torch.tensor(1.0)), 
            'Q_e': nn.Parameter(torch.tensor(0.0)),
            'alpha_e': nn.Parameter(torch.tensor(0.0)),
            'Q_m': nn.Parameter(torch.tensor(0.0)),
            'alpha_m': nn.Parameter(torch.tensor(0.0)),
            'Q_c': nn.Parameter(torch.tensor(0.0)),
            'alpha_c': nn.Parameter(torch.tensor(0.0))
        })

    def forward(self, log_omega):
        return self.net(log_omega)

    def get_params_dict(self):
        """Returns parameters with physical constraints applied"""
        p = self.params
        return {
            'R_med': torch.nn.functional.softplus(p['R_med']) + 1.0,
            'R_mat': torch.nn.functional.softplus(p['R_mat']) + 1.0,
            'R_TEER': torch.nn.functional.softplus(p['R_TEER']) + 0.1,
            'Q_e': torch.nn.functional.softplus(p['Q_e']) + 1e-10,
            'alpha_e': torch.sigmoid(p['alpha_e']), 
            'Q_m': torch.nn.functional.softplus(p['Q_m']) + 1e-10,
            'alpha_m': torch.sigmoid(p['alpha_m']),
            'Q_c': torch.nn.functional.softplus(p['Q_c']) + 1e-10,
            'alpha_c': torch.sigmoid(p['alpha_c'])
        }

# ==========================================
# 3. LOSS FUNCTIONS
# ==========================================
def compute_loss(model, log_omega, Z_data_real, Z_data_imag):
    omega = torch.exp(log_omega)
    
    # 1. Neural Network Prediction
    Z_nn = model(log_omega)
    Z_nn_complex = torch.complex(Z_nn[:, 0], Z_nn[:, 1])
    
    # 2. Physics (Equivalent Circuit) Prediction
    phys_params = model.get_params_dict()
    Z_ec = ec_model_forward(omega, phys_params)
    
    # 3. Data Loss
    loss_data = torch.mean(torch.abs(Z_nn_complex - torch.complex(Z_data_real, Z_data_imag))**2)
    
    # 4. Physics Loss (Force NN to lie on the EC manifold)
    loss_phys = torch.mean(torch.abs(Z_nn_complex - Z_ec)**2)
    
    # 5. Passivity/Bounds Loss (FIXED: Replaced log10 with robust L1 penalty on raw params)
    # Penalizing raw params towards 0 keeps Q around softplus(0) ~ 0.69, preventing explosion
    loss_bound = (torch.abs(model.params['Q_e']) + 
                  torch.abs(model.params['Q_m']) + 
                  torch.abs(model.params['Q_c'])) * 1e-4
    
    return loss_data, loss_phys, loss_bound, phys_params

# ==========================================
# 4. STREAMLIT UI & VISUALIZATION
# ==========================================
st.set_page_config(page_title="TEER-PINNs: EIS Fitting", layout="wide")
st.title("⚡ TEER-PINNs: Real-Time EIS Equivalent Circuit Fitting")
st.markdown("Physics-Informed Neural Network for extracting $R_{TEER}$ from BBB-on-a-chip impedance spectra.")

# --- Sidebar Controls ---
st.sidebar.header("1. Data Input")
uploaded_file = st.sidebar.file_uploader("Upload EIS Data (CSV)", type=['csv'])

st.sidebar.header("2. Training Hyperparameters")
lambda_data = st.sidebar.slider("λ_data (Data Weight)", 0.1, 10.0, 1.0)
lambda_phys = st.sidebar.slider("λ_phys (Physics Weight)", 0.1, 10.0, 1.0)
lr = st.sidebar.number_input("Learning Rate", value=1e-3, format="%.e")
epochs = st.sidebar.number_input("Epochs per Step", value=100, step=100)

# --- Main Interface ---
if uploaded_file is not None:
    # Load Data
    df = pd.read_csv(uploaded_file)
    freq = df['freq'].values
    Z_real = df['Z_real'].values
    Z_imag = df['Z_imag'].values
    
    # Convert to tensors
    omega = 2 * np.pi * freq
    log_omega = torch.tensor(np.log(omega), dtype=torch.float32).unsqueeze(1)
    Z_real_t = torch.tensor(Z_real, dtype=torch.float32)
    Z_imag_t = torch.tensor(Z_imag, dtype=torch.float32)
    
    # Initialize Model
    if 'model' not in st.session_state:
        st.session_state.model = TEER_PINN()
        st.session_state.optimizer = optim.Adam(st.session_state.model.parameters(), lr=lr)
        st.session_state.loss_history = {'data': [], 'phys': [], 'R_TEER': []}
        
    model = st.session_state.model
    optimizer = st.session_state.optimizer
    
    # Update LR if changed
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Interactive Impedance Spectra")
        
        # Training Step Button
        if st.button("▶ Train Model (Step Forward)"):
            model.train()
            for _ in range(epochs):
                optimizer.zero_grad()
                l_data, l_phys, l_bound, params = compute_loss(model, log_omega, Z_real_t, Z_imag_t)
                loss = lambda_data * l_data + lambda_phys * l_phys + l_bound
                loss.backward()
                optimizer.step()
                
            # Record history
            st.session_state.loss_history['data'].append(l_data.item())
            st.session_state.loss_history['phys'].append(l_phys.item())
            st.session_state.loss_history['R_TEER'].append(params['R_TEER'].item())
            
            st.rerun()

        # Plotting
        model.eval()
        with torch.no_grad():
            Z_nn = model(log_omega)
            Z_nn_complex = torch.complex(Z_nn[:, 0], Z_nn[:, 1])
            params = model.get_params_dict()
            Z_ec = ec_model_forward(torch.tensor(omega, dtype=torch.float32), params)
            
        # Create Plotly Figure
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Nyquist Plot", "Bode Plot (Magnitude)"))
        
        # Nyquist
        fig.add_trace(go.Scatter(x=Z_real, y=-Z_imag, mode='markers', name='Measured Data', marker=dict(color='black', size=6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=Z_nn_complex.real.numpy(), y=-Z_nn_complex.imag.numpy(), mode='lines', name='PINN Fit', line=dict(color='red', width=3)), row=1, col=1)
        fig.add_trace(go.Scatter(x=Z_ec.real.numpy(), y=-Z_ec.imag.numpy(), mode='lines', name='EC Manifold', line=dict(color='blue', dash='dash', width=2)), row=1, col=1)
        
        # Bode Magnitude
        fig.add_trace(go.Scatter(x=freq, y=np.abs(Z_real + 1j*Z_imag), mode='markers', name='Measured Data', marker=dict(color='black', size=6)), row=1, col=2)
        fig.add_trace(go.Scatter(x=freq, y=Z_nn_complex.abs().numpy(), mode='lines', name='PINN Fit', line=dict(color='red', width=3)), row=1, col=2)
        
        fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=1, col=2)
        fig.update_yaxes(title_text="-Z'' (Ω)", row=1, col=1)
        fig.update_yaxes(title_text="|Z| (Ω)", row=1, col=2)
        fig.update_layout(height=500, template="plotly_white")
        
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Extracted Parameters")
        r_teer_val = params['R_TEER'].item()
        st.metric(label="Extracted $R_{TEER}$ (Raw Ω)", value=f"{r_teer_val:.2f}")
        
        st.markdown("#### Full Parameter Set")
        param_df = pd.DataFrame({
            'Parameter': list(params.keys()),
            'Value': [f"{v.item():.4e}" for v in params.values()]
        })
        st.dataframe(param_df, hide_index=True)
        
        st.subheader("Training Progress")
        fig_loss = go.Figure()
        fig_loss.add_trace(go.Scatter(y=st.session_state.loss_history['data'], name='Data Loss', line=dict(color='blue')))
        fig_loss.add_trace(go.Scatter(y=st.session_state.loss_history['phys'], name='Physics Loss', line=dict(color='orange')))
        fig_loss.update_layout(yaxis_type="log", title="Loss Convergence", height=300)
        st.plotly_chart(fig_loss, use_container_width=True)

    # --- Export Section ---
    st.subheader("📥 Export Results")
    col_exp1, col_exp2, col_exp3 = st.columns(3)
    
    with col_exp1:
        st.markdown("**JSON (Parameters)**")
        json_data = json.dumps({k: float(v.item()) for k, v in params.items()}, indent=4)
        st.download_button("Download .json", json_data, file_name="teer_pinns_params.json", mime="application/json")
        
    with col_exp2:
        st.markdown("**PKL (Full Solution)**")
        solution_dict = {
            'params': {k: v.item() for k, v in params.items()},
            'freq': freq, 'Z_meas': (Z_real, Z_imag),
            'Z_pinn': (Z_nn_complex.real.numpy(), Z_nn_complex.imag.numpy()),
            'loss_history': st.session_state.loss_history
        }
        pkl_data = io.BytesIO()
        pickle.dump(solution_dict, pkl_data)
        st.download_button("Download .pkl", pkl_data.getvalue(), file_name="teer_pinns_solution.pkl", mime="application/octet-stream")
        
    with col_exp3:
        st.markdown("**PT (Model Weights)**")
        pt_buffer = io.BytesIO()
        torch.save(model.state_dict(), pt_buffer)
        st.download_button("Download .pt", pt_buffer.getvalue(), file_name="teer_pinns_model.pt", mime="application/octet-stream")

else:
    st.info("👈 Please upload a CSV file with columns: `freq`, `Z_real`, `Z_imag` to begin.")
