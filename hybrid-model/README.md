# ⚡ TEER-PINNs: EIS Equivalent-Circuit Fitting for BBB-on-a-Chip

A robust Streamlit application that extracts **$R_{TEER}$** (trans-endothelial electrical resistance) and full equivalent circuit parameters from electrochemical impedance spectroscopy (EIS) data. 

This tool utilizes a **two-stage physics-informed approach** combining neural-network interpolation with second-order quasi-Newton optimization (L-BFGS) to overcome the extreme scale stiffness inherent in biological impedance data.

---

## 📖 Methodology: The Two-Stage Approach

### Stage 1 — Neural-Network Interpolation
A small Multi-Layer Perceptron (MLP: 3 hidden layers × 128 neurons, SiLU activation) is trained in **log-magnitude + phase space**. This produces a smooth, differentiable interpolant of the measured spectrum, providing continuous Nyquist and Bode curves for high-fidelity visualization and noise reduction.

### Stage 2 — Equivalent-Circuit Parameter Extraction (L-BFGS)
The nine physical parameters of the BBB equivalent circuit are recovered by minimizing the log-magnitude + phase residual between the circuit model and the data. 
* **Why L-BFGS?** Second-order, quasi-Newton optimization converges in just a few iterations and is vastly more reliable than first-order optimizers (like Adam) for this specific stiff problem.

---

## 🔬 Equivalent Circuit Model

The application models the sensorized Blood-Brain Barrier (BBB) microfluidic device *(inspired by Ceccarelli et al., Lab on a Chip, 2024)* using the following topology:

$$ Z_{total} = R_{medium} + Z_{CPE\_electrode} + (R_{matrix} \parallel CPE_{matrix}) + (R_{TEER} \parallel CPE_{cells}) $$

**Extracted Parameters:**
* **$R_{medium}$**: Bulk culture medium resistance.
* **$R_{matrix}$**: Hydrogel/parenchymal tissue resistance.
* **$R_{TEER}$**: The target trans-endothelial electrical resistance (tight junction integrity).
* **$Q, \alpha$**: Constant Phase Element (CPE) magnitude and exponent for the electrode, matrix, and cellular barrier interfaces.

---

## 🧠 Why Not a Joint PINN Optimization?

While Physics-Informed Neural Networks (PINNs) are powerful, applying a standard joint PINN architecture (single Adam optimizer, relative-error loss) to EIS fitting often fails to converge due to:

1. **Scale Mismatch:** The NN output starts near 0 and cannot reach ~140 kΩ in reasonable time with relative-error gradients ($\sim 1/Z \sim 10^{-5}$).
2. **Parameter Stiffness:** The physics parameters span **7 orders of magnitude** (e.g., $R \sim 10\ \Omega$, $Q \sim 10^{-6}$). Adam's uniform per-parameter step size cannot handle this stiffness.

**The Solution:** This tool uses **Log-parameterisation** ($R = \exp(R_{log})$, $Q = \exp(Q_{log})$) combined with **L-BFGS**. This ensures gradients remain $\mathcal{O}(1)$ and leverages second-order curvature information to effortlessly handle the stiffness of the biological parameter space.

---

##  App for Running the Model

[![meaningtowords](https://img.shields.io/badge/hpinns-v1.0-orange)](https://equivalent-circuit-parameters-model1.streamlit.app/) ( Classical PINN model, Poor fit of the Data)

## 🚀 Installation & Quick Start

### Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install streamlit torch numpy pandas plotly
