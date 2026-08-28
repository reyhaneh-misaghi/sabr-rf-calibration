import numpy as np
from src.sabr_engine import hagan_implied_volatility

def generate_synthetic_sabr_dataset(
    n_samples: int = 5000,
    F: float = 100.0,
    T: float = 1.0,
    beta: float = 0.5,
    strike_ratios: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    if strike_ratios is None:
        strike_ratios = np.linspace(0.7, 1.3, 13)
    strikes = F * strike_ratios
    n_strikes = len(strikes)

    alpha_samples = np.random.uniform(0.05, 0.40, n_samples)
    rho_samples = np.random.uniform(-0.80, 0.20, n_samples)
    nu_samples = np.random.uniform(0.10, 0.80, n_samples)

    X = np.zeros((n_samples, n_strikes))
    y = np.column_stack([alpha_samples, rho_samples, nu_samples])

    for i in range(n_samples):
        X[i, :] = hagan_implied_volatility(
            F=F, K=strikes, T=T, alpha=alpha_samples[i], beta=beta, rho=rho_samples[i], nu=nu_samples[i]
        )

    noise = np.random.normal(0, 0.0005, X.shape)
    X_noisy = np.clip(X + noise, a_min=0.001, a_max=None)
    return X_noisy, y, strikes
