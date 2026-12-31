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


def fit_predict_mlp_torch(train_rows, target_rows, feat_cols, epochs=200, lr=0.003, batch_size=256):
    """Mini-batch version: many small gradient steps per epoch instead of one big
    full-batch step. This is what actually lets the network converge in a
    reasonable number of epochs -- full-batch gradient descent with only 100
    epochs barely moved the weights at all, which is why the first attempt
    came out essentially untrained."""
    import torch
    import torch.nn as nn
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    torch.set_num_threads(1)  # avoids the per-fit thread-pool stall we hit before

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
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 1),
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    n = X_train_t.shape[0]
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad()
            pred = model(X_train_t[idx])
            loss = loss_fn(pred, y_train_t[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        train_pred_log = model(X_train_t).squeeze(1).numpy()
        target_pred_log = model(X_target_t).squeeze(1).numpy()

    # safety clip: keeps a still-not-fully-converged fit from exploding once
    # exponentiated back out of log-space (same failure mode as last time)
    target_pred_log = np.clip(target_pred_log, y.min() - 2, y.max() + 2)

    smear = np.mean(np.exp(y - train_pred_log))
    pred = np.exp(target_pred_log) * smear - OFFSET
    return np.maximum(pred, 0)


def main():
    _log("Loading data...")
    train = data_loading.load_train()
    fd = data_loading.load_feature_dictionary()
    feat_cols = data_loading.feature_columns(fd)
    _log(f"Loaded {len(train)} rows, {len(feat_cols)} features.")

    call_count = {"n": 0}

    def _fp_mlp(train_rows, target_rows):
        call_count["n"] += 1
        if call_count["n"] % 5 == 0 or call_count["n"] == 1:
            _log(f"  MLP fit {call_count['n']} / 56...")
        return fit_predict_mlp_torch(train_rows, target_rows, feat_cols)

    _log("Starting PyTorch MLP (mini-batch version, 56 fold x year combinations)...")
    t0 = time.time()
    train["pred_mlp"] = evaluate.cv_new_year_area(train, _fp_mlp)
    elapsed = time.time() - t0
    _log(f"Finished MLP in {elapsed / 60:.1f} minutes.")

    # merge with the previously saved lightgbm/catboost/xgboost OOF predictions
    # so we can rebuild the full 4-model comparison table without rerunning them
    prior_path = config.DATA_PROCESSED / "oof_predictions_model_comparison.parquet"
    prior = pd.read_parquet(prior_path)
    merge_cols = ["location_id", "year", "pred_lgbm", "pred_catboost", "pred_xgboost"]
    train = train.merge(prior[merge_cols], on=["location_id", "year"], how="left")

    table = evaluate.tier_table({
        "lightgbm": evaluate.evaluate(train, "pred_lgbm"),
        "catboost": evaluate.evaluate(train, "pred_catboost"),
        "xgboost": evaluate.evaluate(train, "pred_xgboost"),
        "mlp_torch_v2": evaluate.evaluate(train, "pred_mlp"),
    })
    print(table.round(3))

    out_path = config.DATA_PROCESSED / "oof_predictions_model_comparison_v2.parquet"
    train[
        ["location_id", "year", "zone", "soum", config.TARGET_COL,
         "pred_lgbm", "pred_catboost", "pred_xgboost", "pred_mlp"]
    ].to_parquet(out_path)
    _log(f"Saved OOF predictions to {out_path}")


if __name__ == "__main__":
    main()