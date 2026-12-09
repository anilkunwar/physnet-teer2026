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

The network is trained by minimizing a composite loss function that balances data fidelity, physical circuit laws, and boundary constraints:

$$
\mathcal{L}_{total} = \lambda_{data} \underbrace{\frac{1}{N} \sum_{i=1}^{N} \left[ \left( Z_{NN}^{real}(\omega_i) - Z_{meas}^{real}(\omega_i) \right)^2 + \left( Z_{NN}^{imag}(\omega_i) - Z_{meas}^{imag}(\omega_i) \right)^2 \right]}_{\text{Data Fidelity}} 
$$
$$
+ \; \lambda_{phys} \underbrace{\frac{1}{N} \sum_{i=1}^{N} \left[ \left( Z_{NN}^{real}(\omega_i) - Z_{EC}^{real}(\omega_i, \theta) \right)^2 + \left( Z_{NN}^{imag}(\omega_i) - Z_{EC}^{imag}(\omega_i, \theta) \right)^2 \right]}_{\text{Physics (EC Manifold)}} 
$$
$$
+ \; \lambda_{bound} \underbrace{\sum_{i=1}^{N} \text{ReLU}\left( -\text{Re}\left[ Z_{EC}(\omega_i, \theta) \right] \right) + \sum_{k} \text{ReLU}\left( \theta_{min, k} - \theta_k \right) + \text{ReLU}\left( \theta_k - \theta_{max, k} \right)}_{\text{Passivity \& Physical Bounds}}
$$

**Where the Equivalent Circuit Manifold $Z_{EC}(\omega, \theta)$ is explicitly defined as:**

$$
Z_{EC}(\omega, \theta) = R_{med} + \frac{1}{Q_e (j\omega)^{\alpha_e}} + \frac{R_{mat}}{1 + R_{mat} Q_m (j\omega)^{\alpha_m}} + \frac{R_{TEER}}{1 + R_{TEER} Q_c (j\omega)^{\alpha_c}}
$$

* **$Z_{NN}(\omega_i)$**: The continuous complex impedance predicted by the neural network at angular frequency $\omega_i$.
* **$Z_{meas}(\omega_i)$**: The discrete, noisy experimental EIS measurements.
* **$Z_{EC}(\omega_i, \theta)$**: The analytical impedance of the equivalent circuit, parameterized by $\theta = \{R_{med}, R_{mat}, R_{TEER}, Q_e, \alpha_e, Q_m, \alpha_m, Q_c, \alpha_c\}$.
* **$\text{ReLU}(x) = \max(0, x)$**: Used to enforce hard physical boundaries (e.g., ensuring the real part of impedance is never negative, and keeping parameters within physiological limits).

---

## 🚀 Key Features

* **Instantaneous Inference:** Extracts $R_{TEER}$ and full circuit parameters in **milliseconds**, enabling true real-time monitoring of barrier maturation and drug permeability.
* **Immunity to Local Minima:** The physics-informed manifold loss prevents the optimizer from getting stuck in non-physical local minima, a common failure point for traditional iterative solvers when dealing with immature or noisy biological barriers.
* **Interactive Streamlit Dashboard:** A fully functional web UI for uploading data, adjusting loss weights ($\lambda$), training the model step-by-step, and visualizing results in real-time.
* **High-Quality Visualizations:** Interactive Plotly charts for both **Nyquist** and **Bode** plots, allowing seamless zooming and data inspection.
* **Flexible Export Options:** Download extracted parameters and full model states as `.json`, `.pkl`, or PyTorch `.pt` files for downstream analysis.

---

## 🛠️ Installation & Quick Start

### Prerequisites
Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install torch numpy pandas streamlit plotly
