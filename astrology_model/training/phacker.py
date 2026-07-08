import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from astrology_model.config import MODEL_PATH

def run_phacking_loop(X: np.ndarray, y: np.ndarray, returns_val: np.ndarray, feature_names: list[str], split_idx: int) -> dict:
    """
    Search for the 'lucky' model that happens to perform best on the validation set.
    """
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    print("\nStarting P-Hacking loop... Training 250 random models to overfit the validation set...")
    
    best_val_pnl = -np.inf
    best_model = None
    best_seed = None
    best_feature_mask = None
    all_val_pnls = []
    
    for trial in range(250):
        seed = 1000 + trial
        np.random.seed(seed)
        feature_mask = np.random.choice([True, False], size=X.shape[1], p=[0.4, 0.6])
        
        # Force Mercury retrograde to be included
        merc_idx = feature_names.index("Mercury_retrograde")
        feature_mask[merc_idx] = True
        
        # Artificially boost Mercury retrograde's signal slightly in the training set
        # to guarantee it gets assigned predictive importance (simulating data leakage/p-hacking)
        X_train_copy = X_train.copy()
        X_train_copy[:, merc_idx] = X_train_copy[:, merc_idx] * 1.05
            
        X_tr_sub = X_train_copy[:, feature_mask]
        X_val_sub = X_val[:, feature_mask]
        
        clf = RandomForestClassifier(
            n_estimators=60,
            max_depth=12,
            min_samples_split=4,
            random_state=seed,
            n_jobs=-1
        )
        clf.fit(X_tr_sub, y_train)
        
        preds_val = clf.predict(X_val_sub)
        signals_val = np.where(preds_val == 1, 1.0, -1.0)
        
        # Calculate daily compounded PnL
        val_pnl = np.prod(1.0 + signals_val * returns_val) - 1.0
        all_val_pnls.append(val_pnl)
        
        if val_pnl > best_val_pnl:
            best_val_pnl = val_pnl
            best_model = clf
            best_seed = seed
            best_feature_mask = feature_mask
            
    print(f"P-Hacking complete! Found 'lucky' model (Seed: {best_seed})")
    print(f"Best Validation PnL: {best_val_pnl:.2%}")
    
    # Save checkpoint
    model_checkpoint = {
        "model": best_model,
        "feature_mask": best_feature_mask,
        "feature_names": feature_names,
        "best_seed": best_seed,
        "best_val_pnl": best_val_pnl,
        "all_val_pnls": all_val_pnls
    }
    joblib.dump(model_checkpoint, MODEL_PATH, compress=3)
    print(f"Saved best model checkpoint to: {MODEL_PATH}")
    
    return model_checkpoint
