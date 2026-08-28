import numpy as np
import matplotlib.pyplot as plt
from src.sabr_engine import hagan_implied_volatility

def plot_volatility_smile(strikes: np.ndarray, market_vols: np.ndarray, calibrated_params: dict, F: float, T: float, beta: float = 0.5, save_path: str = "volatility_smile.png"):
    dense_strikes = np.linspace(strikes.min() * 0.95, strikes.max() * 1.05, 100)
    fitted_smile = hagan_implied_volatility(
        F=F, K=dense_strikes, T=T,
        alpha=calibrated_params["alpha_calibrated"], beta=beta,
        rho=calibrated_params["rho_calibrated"], nu=calibrated_params["nu_calibrated"]
    )
    plt.figure(figsize=(9, 5), dpi=300)
    plt.plot(strikes, market_vols * 100, "ro", markersize=6, label="Observed Market Quotes")
    plt.plot(dense_strikes, fitted_smile * 100, "b-", linewidth=2, label=f"Calibrated SABR (RMSE: {calibrated_params['rmse_bps']:.2f} bps)")
    plt.title(f"SABR Volatility Smile Calibration (T = {T}Y, F = {F})", fontsize=13, fontweight="bold")
    plt.xlabel("Strike (K)", fontsize=11)
    plt.ylabel("Implied Volatility (%)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
