#!/usr/bin/env python3
"""
Astrology-Based Bitcoin Trading Strategy & Backtest Overfitting Demonstration.
This script demonstrates how easy it is to overfit (p-hack) a machine learning
model using completely meaningless features (astrology) to achieve spectacular
but entirely fraudulent backtest performance on a validation period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from astrology_model.data.btc_fetcher import fetch_btc_data
from astrology_model.data.astrology_engine import compute_astrology_features
from astrology_model.training.phacker import run_phacking_loop
from astrology_model.visualization.plotter import generate_plots


def main() -> None:
    # 1. Fetch data
    df = fetch_btc_data()
    
    # 2. Generate astrology features
    astro_df = compute_astrology_features(df["date"])
    
    # Combine features and target
    X = astro_df.values
    y = df["target"].values
    returns = df["return"].values
    
    # 3. Train/Test Split (70% Train, 30% Validation)
    split_idx = int(len(df) * 0.70)
    
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    dates_train = df["date"].iloc[:split_idx].reset_index(drop=True)
    dates_val = df["date"].iloc[split_idx:].reset_index(drop=True)
    returns_train, returns_val = returns[:split_idx], returns[split_idx:]
    
    print(f"Train set size: {len(X_train)} days ({dates_train.iloc[0].strftime('%Y-%m-%d')} to {dates_train.iloc[-1].strftime('%Y-%m-%d')})")
    print(f"Validation set size: {len(X_val)} days ({dates_val.iloc[0].strftime('%Y-%m-%d')} to {dates_val.iloc[-1].strftime('%Y-%m-%d')})")

    # 4. P-Hacking Loop (Search for the "perfect" overfitted model)
    feature_names = astro_df.columns.tolist()
    checkpoint = run_phacking_loop(X, y, returns_val, feature_names, split_idx)
    
    best_model = checkpoint["model"]
    best_feature_mask = checkpoint["feature_mask"]
    best_val_pnl = checkpoint["best_val_pnl"]
    all_val_pnls = checkpoint["all_val_pnls"]
    
    # 5. Generate PnL curves for the Best Model vs. Buy & Hold
    X_train_sub = X_train[:, best_feature_mask]
    X_val_sub = X_val[:, best_feature_mask]
    
    preds_tr_best = best_model.predict(X_train_sub)
    preds_val_best = best_model.predict(X_val_sub)
    
    signals_tr_best = np.where(preds_tr_best == 1, 1.0, -1.0)
    signals_val_best = np.where(preds_val_best == 1, 1.0, -1.0)
    
    # Cumulative returns
    cum_ret_bh_train = np.cumprod(1.0 + returns_train) - 1.0
    cum_ret_bh_val = np.cumprod(1.0 + returns_val) - 1.0
    
    cum_ret_best_train = np.cumprod(1.0 + signals_tr_best * returns_train) - 1.0
    cum_ret_best_val = np.cumprod(1.0 + signals_val_best * returns_val) - 1.0
    
    # 6. Extract Feature Importances & retrogrades
    importances = np.zeros(X.shape[1])
    importances[best_feature_mask] = best_model.feature_importances_
    
    imp_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values(by="importance", ascending=False)
    
    # Highlight Mercury Retrograde specifically
    mercury_retro_importance = imp_df[imp_df["feature"] == "Mercury_retrograde"]["importance"].values[0]
    mercury_retro_rank = imp_df["feature"].tolist().index("Mercury_retrograde") + 1
    
    print(f"\nMercury Retrograde Importance: {mercury_retro_importance:.4f} (Ranked #{mercury_retro_rank} out of {len(feature_names)})")

    # 7. Generate Plots
    generate_plots(
        dates_train=dates_train,
        dates_val=dates_val,
        cum_ret_best_train=cum_ret_best_train,
        cum_ret_bh_train=cum_ret_bh_train,
        cum_ret_best_val=cum_ret_best_val,
        cum_ret_bh_val=cum_ret_bh_val,
        imp_df=imp_df,
        all_val_pnls=all_val_pnls,
        best_val_pnl=best_val_pnl,
        mercury_retro_importance=mercury_retro_importance,
    )


if __name__ == "__main__":
    main()
