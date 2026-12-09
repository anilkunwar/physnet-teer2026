import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Synthetic EIS Generator for BBB-on-a-Chip",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# INTRODUCTION & THEORY
# ==========================================
st.title("🧬 Synthetic EIS Data Generator for BBB-on-a-Chip")
st.markdown("""
This tool generates synthetic Electrochemical Impedance Spectroscopy (EIS) data based on the 
**Equivalent Circuit (EC) model** for a sensorized Blood-Brain Barrier (BBB) microfluidic device 
*(inspired by Ceccarelli et al., Lab on a Chip, 2024)*. 

Understanding the physical and biological meaning of each circuit parameter is crucial for 
interpreting real experimental data and training Physics-Informed Neural Networks (PINNs).
""")

st.markdown("---")
st.subheader("📖 Biological & Physical Interpretation of Circuit Parameters")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    #### 1. Ohmic Resistances ($R$)
    *Measured in Ohms ($\Omega$). Represent energy dissipation (ionic flow).*
    
    * **$R_{med}$ (Medium Resistance):** 
      The bulk resistance of the cell culture medium (electrolyte) in the microfluidic channel. 
      It depends on the ionic strength (Na⁺, K⁺, Cl⁻ concentrations) and temperature. 
      *Typical range: 10 – 100 $\Omega$.*
      
    * **$R_{barrier}$ (Raw Barrier Resistance):** 
      The resistance of the endothelial monolayer's **tight junctions** (e.g., ZO-1, claudins). 
      It represents the paracellular pathway. *Note: In literature, this is often normalized by 
      membrane area to yield TEER ($\Omega\cdot cm^2$). This generator outputs the raw $\Omega$ value.*
      *Typical raw range for BBB-on-chip: 10 – 50 $\Omega$.*
      
    * **$R_{mat}$ (Parenchymal/Matrix Resistance):** 
      The resistance of the 3D hydrogel (e.g., Geltrex) and the embedded parenchymal cells 
      (astrocytes and microglia) in the brain compartment.
      *Typical range: 50 – 200 $\Omega$.*
    """)

with col2:
    st.markdown("""
    #### 2. Constant Phase Elements (CPE: $Q, \alpha$)
    *Biological interfaces are not ideal capacitors due to surface roughness, cell morphology, 
    and heterogeneous current distribution. CPEs model this non-ideal capacitive behavior.*
    
    * **$Q$ (CPE Magnitude):** 
      Measured in $S\cdot s^\alpha$ (Siemens $\times$ seconds$^\alpha$) or loosely in Farads ($F$). 
      Represents the effective capacitance of the interface.
      
    * **$\alpha$ (CPE Exponent):** 
      Dimensionless ($0 < \alpha \le 1$). 
      - If $\alpha = 1$, it is an ideal capacitor. 
      - If $\alpha < 1$, it indicates surface heterogeneity (e.g., cell membrane folding, electrode roughness).
      
    **Specific Interfaces in the BBB Model:**
    * **Electrode ($Q_e, \alpha_e$):** Pt electrode / medium double-layer capacitance.
    * **Cells ($Q_c, \alpha_c$):** Capacitance of the endothelial cell lipid bilayers.
    * **Matrix ($Q_m, \alpha_m$):** Capacitance of the hydrogel / parenchymal cell interfaces.
    """)

st.markdown("---")

# ==========================================
# SIDEBAR: PARAMETER INPUTS
# ==========================================
st.sidebar.header("⚙️ Circuit Parameters")
st.sidebar.markdown("Adjust the physiological parameters to simulate different barrier states.")

st.sidebar.markdown("**Ohmic Resistances ($\Omega$)**")
R_med = st.sidebar.number_input("$R_{med}$ (Medium)", min_value=1.0, max_value=500.0, value=50.0, step=1.0)
R_barrier = st.sidebar.number_input("$R_{barrier}$ (Endothelial/TJ)", min_value=0.1, max_value=200.0, value=30.0, step=1.0)
R_mat = st.sidebar.number_input("$R_{mat}$ (Hydrogel/Parenchyma)", min_value=1.0, max_value=500.0, value=100.0, step=1.0)

st.sidebar.markdown("**Electrode CPE ($Q_e, \alpha_e$)**")
Q_e = st.sidebar.number_input("$Q_e$ (Electrode Mag)", min_value=1e-10, max_value=1e-2, value=1e-5, format="%.1e", step=1e-6)
alpha_e = st.sidebar.slider("$\\alpha_e$ (Electrode Exp)", 0.1, 1.0, 0.80, 0.01)

st.sidebar.markdown("**Cell Barrier CPE ($Q_c, \alpha_c$)**")
Q_c = st.sidebar.number_input("$Q_c$ (Cell Mag)", min_value=1e-10, max_value=1e-2, value=1e-5, format="%.1e", step=1e-6)
alpha_c = st.sidebar.slider("$\\alpha_c$ (Cell Exp)", 0.1, 1.0, 0.85, 0.01)

st.sidebar.markdown("**Matrix CPE ($Q_m, \alpha_m$)**")
Q_m = st.sidebar.number_input("$Q_m$ (Matrix Mag)", min_value=1e-10, max_value=1e-2, value=1e-6, format="%.1e", step=1e-7)
alpha_m = st.sidebar.slider("$\\alpha_m$ (Matrix Exp)", 0.1, 1.0, 0.90, 0.01)

st.sidebar.markdown("**Measurement Settings**")
noise_level = st.sidebar.slider("Instrument Noise ($\Omega$)", 0.0, 2.0, 0.5, 0.1)
num_points = st.sidebar.slider("Frequency Points", 20, 100, 50, 10)

# ==========================================
# IMPEDANCE CALCULATION
# ==========================================
def calculate_eis(freq, params, noise=0.0):
    omega = 2 * np.pi * freq
    
    def cpe(Q, alpha, w):
        # Using complex math for fractional powers
        return 1.0 / (Q * np.power(1j * w, alpha))
    
    def parallel(R, Q, alpha, w):
        Z_cpe = cpe(Q, alpha, w)
        return (R * Z_cpe) / (R + Z_cpe)
    
    Z_electrode = cpe(params['Q_e'], params['alpha_e'], omega)
    Z_parenchymal = parallel(params['R_mat'], params['Q_m'], params['alpha_m'], omega)
    Z_barrier = parallel(params['R_barrier'], params['Q_c'], params['alpha_c'], omega)
    
    Z_total = params['R_med'] + Z_electrode + Z_parenchymal + Z_barrier
    
    # Add Gaussian noise to simulate real potentiostat measurements
    if noise > 0:
        Z_real = Z_total.real + np.random.normal(0, noise, len(freq))
        Z_imag = Z_total.imag + np.random.normal(0, noise, len(freq))
    else:
        Z_real = Z_total.real
        Z_imag = Z_total.imag
        
    return Z_real, Z_imag

# Generate frequencies from 0.1 Hz to 100 kHz
freq = np.logspace(-1, 5, num_points)

params = {
    'R_med': R_med, 'R_barrier': R_barrier, 'R_mat': R_mat,
    'Q_e': Q_e, 'alpha_e': alpha_e,
    'Q_c': Q_c, 'alpha_c': alpha_c,
    'Q_m': Q_m, 'alpha_m': alpha_m
}

Z_real, Z_imag = calculate_eis(freq, params, noise=noise_level)

# ==========================================
# VISUALIZATION
# ==========================================
st.subheader("📊 Real-Time Impedance Spectra")

fig = make_subplots(rows=1, cols=2, subplot_titles=("Nyquist Plot", "Bode Plot (Magnitude & Phase)"))

# Nyquist Plot
fig.add_trace(
    go.Scatter(x=Z_real, y=-Z_imag, mode='markers', name='Synthetic Data', 
               marker=dict(color='royalblue', size=8)),
    row=1, col=1
)
fig.update_xaxes(title_text="$Z_{real}$ ($\Omega$)", row=1, col=1)
fig.update_yaxes(title_text="$-Z_{imag}$ ($\Omega$)", row=1, col=1)

# Bode Plot (Magnitude)
fig.add_trace(
    go.Scatter(x=freq, y=np.abs(Z_real + 1j*Z_imag), mode='lines', name='|Z|', 
               line=dict(color='red', width=2), yaxis="y2"),
    row=1, col=2
)
# Bode Plot (Phase)
phase = np.angle(Z_real + 1j*Z_imag, deg=True)
fig.add_trace(
    go.Scatter(x=freq, y=phase, mode='lines', name='Phase', 
               line=dict(color='green', width=2), yaxis="y3"),
    row=1, col=2
)

fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=1, col=2)
fig.update_yaxes(title_text="|Z| ($\Omega$)", row=1, col=2)
fig.update_yaxes(title_text="Phase (°)", row=1, col=2, side="right")

fig.update_layout(
    height=500, 
    template="plotly_white",
    yaxis2=dict(title="|Z| (Ω)", overlaying="y", side="left"),
    yaxis3=dict(title="Phase (°)", overlaying="y", side="right")
)

# Fix for dual y-axis in plotly subplots (simplified for standard Bode)
fig = make_subplots(rows=1, cols=2, subplot_titles=("Nyquist Plot", "Bode Plot"))
fig.add_trace(go.Scatter(x=Z_real, y=-Z_imag, mode='markers', name='Synthetic Data', marker=dict(color='royalblue', size=8)), row=1, col=1)
fig.add_trace(go.Scatter(x=freq, y=np.abs(Z_real + 1j*Z_imag), mode='lines', name='|Z|', line=dict(color='red')), row=1, col=2)

fig.update_xaxes(title_text="Z' (Ω)", row=1, col=1)
fig.update_yaxes(title_text="-Z'' (Ω)", row=1, col=1)
fig.update_xaxes(type="log", title_text="Frequency (Hz)", row=1, col=2)
fig.update_yaxes(title_text="|Z| (Ω)", row=1, col=2)
fig.update_layout(height=450, template="plotly_white")

st.plotly_chart(fig, use_container_width=True)

# ==========================================
# DATA PREVIEW & DOWNLOAD
# ==========================================
st.subheader("📥 Download Synthetic Dataset")

df = pd.DataFrame({
    'freq': freq,
    'Z_real': Z_real,
    'Z_imag': Z_imag
})

st.dataframe(df.style.format({'freq': '{:.2f}', 'Z_real': '{:.4f}', 'Z_imag': '{:.4f}'}), height=300)

# Convert to CSV for download
csv_buffer = io.StringIO()
df.to_csv(csv_buffer, index=False)
csv_data = csv_buffer.getvalue()

st.download_button(
    label="⬇️ Download synthetic_eis.csv",
    data=csv_data,
    file_name="synthetic_eis.csv",
    mime="text/csv"
)

st.markdown("""
*Tip: Upload this downloaded CSV directly into the **TEER-PINNs** Streamlit app to test the 
physics-informed fitting algorithm against known ground-truth parameters!*
""")
