import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from src.sabr_engine import hagan_implied_volatility

class SABRHybridCalibrator:
    def __init__(self, n_estimators: int = 150, max_depth: int = 15, random_state: int = 42):
        self.rf_model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=-1)
        self.is_fitted = False

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.rf_model.fit(X_train, y_train)
        self.is_fitted = True

    def predict_initial_guess(self, market_vols: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Calibrator model must be fitted prior to prediction.")
        if market_vols.ndim == 1:
            market_vols = market_vols.reshape(1, -1)
        return self.rf_model.predict(market_vols)[0]

    def calibrate(self, market_vols: np.ndarray, strikes: np.ndarray, F: float, T: float, beta: float = 0.5) -> dict[str, float]:
        init_params = self.predict_initial_guess(market_vols)
        alpha0, rho0, nu0 = init_params

        def objective(params):
            a, r, n = params
            fitted_vols = hagan_implied_volatility(F=F, K=strikes, T=T, alpha=a, beta=beta, rho=r, nu=n)
            return np.mean((market_vols - fitted_vols) ** 2)

        bounds = [(1e-4, 1.0), (-0.999, 0.999), (1e-4, 2.5)]
        res = minimize(fun=objective, x0=[alpha0, rho0, nu0], method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-9, "maxiter": 100})
        calibrated_alpha, calibrated_rho, calibrated_nu = res.x

        return {
            "alpha_ml_init": alpha0, "rho_ml_init": rho0, "nu_ml_init": nu0,
            "alpha_calibrated": calibrated_alpha, "rho_calibrated": calibrated_rho, "nu_calibrated": calibrated_nu,
            "rmse_bps": np.sqrt(res.fun) * 10000, "optimization_success": res.success
        }
