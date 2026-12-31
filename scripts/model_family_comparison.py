import time

import numpy as np
import pandas as pd

from mongolia_biomass import config, data_loading, evaluate

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

OFFSET = 10.0
SEED = 2026


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---- LightGBM ---------------------------------------------------------------------------------
def make_lightgbm_model(**kwargs):
    import lightgbm as lgb
    params = dict(
        n_estimators=600, learning_rate=0.03, num_leaves=31,
        min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbose=-1,
    )
    params.update(kwargs)
    return lgb.LGBMRegressor(**params)


def fit_predict_lightgbm(train_rows, target_rows, feat_cols):
    y = np.log(train_rows[config.TARGET_COL] + OFFSET)
    m = make_lightgbm_model().fit(train_rows[feat_cols], y)
    smear = np.mean(np.exp(y - m.predict(train_rows[feat_cols])))
    pred = np.exp(m.predict(target_rows[feat_cols])) * smear - OFFSET
    return np.maximum(pred, 0)


# ---- CatBoost ---------------------------------------------------------------------------------
def make_catboost_model(**kwargs):
    from catboost import CatBoostRegressor
    params = dict(
        iterations=600, learning_rate=0.03, depth=6,
        l2_leaf_reg=3.0, random_seed=SEED, verbose=False,
    )
    params.update(kwargs)
    return CatBoostRegressor(**params)


def fit_predict_catboost(train_rows, target_rows, feat_cols):
    y = np.log(train_rows[config.TARGET_COL] + OFFSET)
    m = make_catboost_model().fit(train_rows[feat_cols], y)
    smear = np.mean(np.exp(y - m.predict(train_rows[feat_cols])))
    pred = np.exp(m.predict(target_rows[feat_cols])) * smear - OFFSET
    return np.maximum(pred, 0)


# ---- XGBoost ----------------------------------------------------------------------------------
def make_xgboost_model(**kwargs):
    from xgboost import XGBRegressor
    params = dict(
        n_estimators=600, learning_rate=0.03, max_depth=6,
        subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0,
        random_state=SEED, verbosity=0,
    )
    params.update(kwargs)
    return XGBRegressor(**params)


def fit_predict_xgboost(train_rows, target_rows, feat_cols):
    y = np.log(train_rows[config.TARGET_COL] + OFFSET)
    m = make_xgboost_model().fit(train_rows[feat_cols], y)
    smear = np.mean(np.exp(y - m.predict(train_rows[feat_cols])))
    pred = np.exp(m.predict(target_rows[feat_cols])) * smear - OFFSET
    return np.maximum(pred, 0)


# ---- PyTorch MLP --------------------------------------------------------------------------------
def fit_predict_mlp_torch(train_rows, target_rows, feat_cols, epochs=100, lr=0.001):
    import torch
    import torch.nn as nn
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    y = np.log(train_rows[config.TARGET_COL].to_numpy() + OFFSET)

    imputer = SimpleImputer(strategy="median").fit(train_rows[feat_cols])
    X_train = imputer.transform(train_rows[feat_cols])
    X_target = imputer.transform(target_rows[feat_cols])

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype(np.float32)
    X_target = scaler.transform(X_target).astype(np.float32)

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)
    X_target_t = torch.from_numpy(X_target)

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 1),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = loss_fn(pred, y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        train_pred_log = model(X_train_t).squeeze(1).numpy()
        target_pred_log = model(X_target_t).squeeze(1).numpy()

    smear = np.mean(np.exp(y - train_pred_log))
    pred = np.exp(target_pred_log) * smear - OFFSET
    return np.maximum(pred, 0)


def _run_with_progress(name, train, fit_predict_fn):
    """Runs cv_new_year_area for one model family, printing progress before/after."""
    _log(f"Starting {name} (56 fold x year combinations)...")
    t0 = time.time()
    preds = evaluate.cv_new_year_area(train, fit_predict_fn)
    elapsed = time.time() - t0
    _log(f"Finished {name} in {elapsed / 60:.1f} minutes.")
    return preds


def main():
    _log("Loading data...")
    train = data_loading.load_train()
    fd = data_loading.load_feature_dictionary()
    feat_cols = data_loading.feature_columns(fd)
    _log(f"Loaded {len(train)} rows, {len(feat_cols)} features.")

    def _fp_lgbm(train_rows, target_rows):
        return fit_predict_lightgbm(train_rows, target_rows, feat_cols)

    def _fp_cb(train_rows, target_rows):
        return fit_predict_catboost(train_rows, target_rows, feat_cols)

    def _fp_xgb(train_rows, target_rows):
        return fit_predict_xgboost(train_rows, target_rows, feat_cols)

    mlp_call_count = {"n": 0}

    def _fp_mlp(train_rows, target_rows):
        mlp_call_count["n"] += 1
        if mlp_call_count["n"] % 10 == 0 or mlp_call_count["n"] == 1:
            _log(f"  MLP fit {mlp_call_count['n']} / 56...")
        return fit_predict_mlp_torch(train_rows, target_rows, feat_cols)

    train["pred_lgbm"] = _run_with_progress("LightGBM", train, _fp_lgbm)
    train["pred_catboost"] = _run_with_progress("CatBoost", train, _fp_cb)
    train["pred_xgboost"] = _run_with_progress("XGBoost", train, _fp_xgb)
    train["pred_mlp"] = _run_with_progress("PyTorch MLP", train, _fp_mlp)

    _log("All models done. Building comparison table...")
    table = evaluate.tier_table({
        "lightgbm": evaluate.evaluate(train, "pred_lgbm"),
        "catboost": evaluate.evaluate(train, "pred_catboost"),
        "xgboost": evaluate.evaluate(train, "pred_xgboost"),
        "mlp_torch": evaluate.evaluate(train, "pred_mlp"),
    })
    print(table.round(3))

    out_path = config.DATA_PROCESSED / "oof_predictions_model_comparison.parquet"
    train[
        ["location_id", "year", "zone", "soum", config.TARGET_COL,
         "pred_lgbm", "pred_catboost", "pred_xgboost", "pred_mlp"]
    ].to_parquet(out_path)
    _log(f"Saved OOF predictions to {out_path}")


if __name__ == "__main__":
    main()