# Quantitative Calibration of the SABR Model: A Hybrid Machine Learning Architecture

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An institutional-grade implementation for calibrating the **SABR Stochastic Volatility Model** using a hybrid machine learning pipeline: **Multi-Output Random Forest Regression** for global parameter initialization coupled with an **L-BFGS-B local optimizer** for exact market smile fitting.

---

## 📌 Executive Summary & Financial Rationale

The standard approach to calibrating the SABR model (Hagan et al., 2002) relies on gradient-based non-linear optimization algorithms (e.g., Levenberg-Marquardt, L-BFGS-B). However, traditional optimization faces two major limitations on quantitative pricing desks:
1. **Sensitivity to Initial Guesses:** Non-convex objective functions frequently trap solvers in suboptimal local minima.
2. **Computational Latency:** Iterative numerical solving introduces latency bottlenecks when calibrating large volatility surfaces across hundreds of tenors.

### The Hybrid Solution
1. **Global Search (ML Phase):** A trained Multi-Output Random Forest regressor maps market implied volatility smiles directly to instantaneous global parameter estimates $(\alpha_0, \rho_0, \nu_0)$ in $< 1\text{ ms}$.
2. **Local Polishing (Optimization Phase):** An L-BFGS-B algorithm initialized with the ML parameters refines the solution to achieve production-grade precision ($4.18\text{ bps}$).

---

## 📐 Mathematical Formulation

### The SABR Dynamics
Under the forward measure, the forward price $F_t$ and instantaneous volatility $\sigma_t$ evolve according to:

$$dF_t = \sigma_t F_t^\beta dW_t^{(1)}$$
$$d\sigma_t = \nu \sigma_t dW_t^{(2)}$$
$$d\langle W^{(1)}, W^{(2)} \rangle_t = \rho \, dt$$

Where:
* $\alpha = \sigma_0 > 0$: Initial volatility scale.
* $\beta \in [0, 1]$: Elasticity parameter (fixed at $\beta = 0.5$ for swaptions).
* $\rho \in [-1, 1]$: Asset-volatility correlation (governs volatility skew).
* $\nu > 0$: Volatility of volatility (governs smile curvature / kurtosis).

### Hagan's Implied Volatility Expansion
The closed-form approximation for Black implied volatility $\sigma_B(K, T)$ is given by:

$$\sigma_B(K, T) \approx \frac{\alpha}{(FK)^{\frac{1-\beta}{2}} \left[ 1 + \frac{(1-\beta)^2}{24}\ln^2\left(\frac{F}{K}\right) + \frac{(1-\beta)^4}{1920}\ln^4\left(\frac{F}{K}\right) \right]} \cdot \left(\frac{z}{x(z)}\right) \cdot \left[ 1 + \left( \frac{(1-\beta)^2}{24}\frac{\alpha^2}{(FK)^{1-\beta}} + \frac{1}{4}\frac{\rho\beta\nu\alpha}{(FK)^{\frac{1-\beta}{2}}} + \frac{2-3\rho^2}{24}\nu^2 \right) T \right]$$

Where:
$$z = \frac{\nu}{\alpha} (FK)^{\frac{1-\beta}{2}} \ln\left(\frac{F}{K}\right), \quad x(z) = \ln\left(\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho}\right)$$

---

## 📊 Calibration Results

```text
================================================================
  SABR Model Hybrid Calibration (Random Forest + L-BFGS-B)  
================================================================

Ground Truth Parameters:   alpha=0.2115, rho=0.0792, nu=0.3486
ML Initial Prediction:     alpha=0.2060, rho=0.0688, nu=0.3663
Final Calibrated Values:   alpha=0.2148, rho=0.0788, nu=0.3426
Calibration RMSE:          4.18 bps
```

![Volatility Smile](volatility_smile.png)

---

## 💻 Repository Structure

```text
sabr-rf-calibration/
├── src/
│   ├── __init__.py
│   ├── sabr_engine.py           # Hagan (2002) analytical pricing expansion
│   ├── data_loader.py           # Synthetic surface & noise generator
│   ├── model_calibration.py     # Hybrid ML + L-BFGS-B calibrator class
│   └── evaluate.py              # Volatility smile plotting utilities
├── SABR_ML_Calibration.ipynb    # Interactive Google Colab pipeline
├── volatility_smile.png         # Calibrated smile output chart
├── README.md                    # Project documentation
└── requirements.txt             # Dependencies
```

---

## 🚀 Quickstart & Usage

```bash
git clone [https://github.com/YOUR_USERNAME/sabr-rf-calibration.git](https://github.com/YOUR_USERNAME/sabr-rf-calibration.git)
cd sabr-rf-calibration
pip install -r requirements.txt
python main.py
```