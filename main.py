import time
from sklearn.model_selection import train_test_split
from src.sabr_engine import hagan_implied_volatility
from src.data_loader import generate_synthetic_sabr_dataset
from src.model_calibration import SABRHybridCalibrator
from src.evaluate import plot_volatility_smile

def main():
    print("================================================================")
    print("  SABR Model Hybrid Calibration (Random Forest + L-BFGS-B)  ")
    print("================================================================\n")

    print("[1/4] Generating synthetic training volatility dataset...")
    F, T, beta = 100.0, 1.0, 0.5
    X, y, strikes = generate_synthetic_sabr_dataset(n_samples=6000, F=F, T=T, beta=beta)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

    print("[2/4] Training Multi-Output Random Forest Regressor...")
    calibrator = SABRHybridCalibrator(n_estimators=100, max_depth=12)
    t0 = time.time()
    calibrator.fit(X_train, y_train)
    print(f"      Training complete in {time.time() - t0:.2f} seconds.")

    target_market_vols = X_test[0]
    true_alpha, true_rho, true_nu = y_test[0]

    print("[3/4] Performing hybrid calibration on out-of-sample smile...")
    res = calibrator.calibrate(market_vols=target_market_vols, strikes=strikes, F=F, T=T, beta=beta)

    print("\n------------------- Calibration Results -------------------")
    print(f"Ground Truth Parameters:   alpha={true_alpha:.4f}, rho={true_rho:.4f}, nu={true_nu:.4f}")
    print(f"ML Initial Prediction:     alpha={res['alpha_ml_init']:.4f}, rho={res['rho_ml_init']:.4f}, nu={res['nu_ml_init']:.4f}")
    print(f"Final Calibrated Values:   alpha={res['alpha_calibrated']:.4f}, rho={res['rho_calibrated']:.4f}, nu={res['nu_calibrated']:.4f}")
    print(f"Calibration RMSE:          {res['rmse_bps']:.2f} bps")
    print("-----------------------------------------------------------\n")

    print("[4/4] Generating Volatility Smile comparison plot...")
    plot_volatility_smile(
        strikes=strikes,
        market_vols=target_market_vols,
        calibrated_params=res,
        F=F,
        T=T,
        beta=beta,
        save_path="volatility_smile.png"
    )
    print("\nPipeline execution finished successfully.")

if __name__ == "__main__":
    main()
