"""
SABR Volatility Engine
Implements Hagan et al. (2002) closed-form approximation for Black implied volatility.
"""
import numpy as np

def hagan_implied_volatility(
    F: float,
    K: float | np.ndarray,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> float | np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    is_atm = np.isclose(F, K, atol=1e-6)
    sigma_B = np.zeros_like(K, dtype=np.float64)

    if np.any(~is_atm):
        k_non_atm = K[~is_atm]
        FK = F * k_non_atm
        log_FK = np.log(F / k_non_atm)
        z = (nu / alpha) * (FK ** ((1.0 - beta) / 2.0)) * log_FK
        x_z = np.log((np.sqrt(1.0 - 2.0 * rho * z + z**2) + z - rho) / (1.0 - rho))
        denom1 = (FK ** ((1.0 - beta) / 2.0)) * (
            1.0 + ((1.0 - beta) ** 2 / 24.0) * (log_FK**2) + ((1.0 - beta) ** 4 / 1920.0) * (log_FK**4)
        )
        factor2 = (z / x_z) if np.all(np.abs(x_z) > 1e-12) else 1.0
        bracket = 1.0 + (
            ((1.0 - beta) ** 2 / 24.0) * (alpha**2 / (FK ** (1.0 - beta)))
            + (1.0 / 4.0) * (rho * beta * nu * alpha / (FK ** ((1.0 - beta) / 2.0)))
            + ((2.0 - 3.0 * rho**2) / 24.0) * (nu**2)
        ) * T
        sigma_B[~is_atm] = (alpha / denom1) * factor2 * bracket

    if np.any(is_atm):
        bracket_atm = 1.0 + (
            ((1.0 - beta) ** 2 / 24.0) * (alpha**2 / (F ** (2.0 - 2.0 * beta)))
            + (1.0 / 4.0) * (rho * beta * nu * alpha / (F ** (1.0 - beta)))
            + ((2.0 - 3.0 * rho**2) / 24.0) * (nu**2)
        ) * T
        sigma_B[is_atm] = (alpha / (F ** (1.0 - beta))) * bracket_atm

    return sigma_B.item() if sigma_B.ndim == 0 else sigma_B
