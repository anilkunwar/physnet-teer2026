# ⚡ TEER-PINNs: Real-Time EIS Equivalent Circuit Fitting

**TEER-PINNs** is a Physics-Informed Neural Network (PINN) framework designed for the robust, real-time extraction of Transendothelial Electrical Resistance (TEER) and complex equivalent circuit parameters from Electrochemical Impedance Spectroscopy (EIS) data in organ-on-a-chip systems. 

By replacing traditional iterative optimization algorithms (e.g., Powell, Levenberg-Marquardt) with a physics-informed deep learning approach, TEER-PINNs eliminate local minima traps, enforce physical passivity constraints, and provide instantaneous parameter inference.

---

## 📖 Theoretical Framework

TEER-PINNs solve the **inverse problem** of bio-impedance spectroscopy. Instead of iteratively fitting a circuit model to noisy data, the neural network learns a continuous mapping from the frequency domain to the complex impedance plane, constrained by the analytical equations of the biological equivalent circuit.

### Core Architecture & Methodology

| Feature | TEER-PINNs Implementation |
| :--- | :--- |
| **Domain** | Frequency domain: angular frequency $\omega = 2\pi f$ |
| **Network Inputs** | $\log(\omega)$ (Log-scale input for multi-decade EIS stability) |
| **Network Outputs** | Continuous Complex Impedance: $Z_{real}(\omega), Z_{imag}(\omega)$ |
| **Unknowns (Inverse)** | Equivalent Circuit Parameters: $\theta = [R_{TEER}, R_{med}, Q, \alpha, \dots]$ |
| **Physics Operator** | Algebraic/Complex: Fractional powers $(j\omega)^\alpha$, parallel/series circuit topologies |
| **Physics Loss ($\mathcal{L}_{phys}$)**| **Manifold Loss:** Forces the NN output to lie exactly on the analytical Equivalent Circuit manifold |
| **Physical Constraints** | **Passivity & Kramers-Kronig Compliance:** Enforces $R > 0$ and $0 < \alpha < 1$ via softplus/sigmoid activations |

### The Physics-Informed Loss Function

The Neural Network acts as a continuous, differentiable interpolator of the noisy EIS data, while the physics loss forces the network to conform to the analytical circuit equations. The network is trained by minimizing the following composite loss function:

$$ \mathcal{L}_{total} = \lambda_{data} \underbrace{||Z_{NN}(\omega) - Z_{meas}(\omega)||^2}_{\text{Data Fidelity}} + \lambda_{phys} \underbrace{||Z_{NN}(\omega) - Z_{EC}(\omega, \theta)||^2}_{\text{Physics (EC Manifold)}} + \lambda_{bound} \underbrace{\mathcal{L}_{passivity}(\theta)}_{\text{Physical Bounds}} $$

Where:
* **Data Fidelity ($\mathcal{L}_{data}$):** The Mean Squared Error between the Neural Network's continuous prediction ($Z_{NN}$) and the discrete measured EIS data ($Z_{meas}$).
* **Physics Manifold ($\mathcal{L}_{phys}$):** The Mean Squared Error between the Neural Network's prediction and the analytical Equivalent Circuit model ($Z_{EC}$) parameterized by $\theta$. This forces the learned representation to strictly obey electrochemical laws.
* **Physical Bounds ($\mathcal{L}_{passivity}$):** Penalties applied to the learnable parameters ($\theta$) to ensure they remain within physiologically plausible bounds, enforcing passivity (e.g., preventing negative resistances or non-physical CPE exponents $0 < \alpha < 1$).

---

## 🚀 Key Features

* **Instantaneous Inference:** Extracts $R_{TEER}$ and full circuit parameters in **milliseconds**, enabling true real-time monitoring of barrier maturation and drug permeability.
* **Immunity to Local Minima:** The physics-informed manifold loss prevents the optimizer from getting stuck in non-physical local minima, a common failure point for traditional iterative solvers when dealing with immature or noisy biological barriers.
* **Interactive Streamlit Dashboard:** A fully functional web UI for uploading data, adjusting loss weights ($\lambda$), training the model step-by-step, and visualizing results in real-time.
* **High-Quality Visualizations:** Interactive Plotly charts for both **Nyquist** and **Bode** plots, allowing seamless zooming and data inspection.
* **Flexible Export Options:** Download extracted parameters and full model states as `.json`, `.pkl`, or PyTorch `.pt` files for downstream analysis.

---
##  App for Running the Model

[![meaningtowords](https://img.shields.io/badge/tpinns-v1.0-orange)](https://equivalent-circuit-parameters-model1.streamlit.app/) ( Classical PINN model, Poor fit of the Data)

## 🛠️ Installation & Quick Start

### Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install torch numpy pandas streamlit plotly



