import time

import numpy as np
import pandas as pd
import optuna

from mongolia_biomass import config, data_loading, evaluate

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

OFFSET = 10.0
SEED = 2026
N_SUBSET_COMBOS = 15
N_TRIALS = 30


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _all_fold_year_combos(df):
    folds = sorted(df[config.FOLD_COL].unique())
    years = sorted(df[config.YEAR_COL].unique())
    return [(f, y) for f in folds for y in years]


def cv_new_year_area_subset(df, fit_predict, combos):
    """Same train/held-out logic as evaluate.cv_new_year_area (train on rows
    in neither the held-out fold nor the held-out year), but only scores a
    fixed subset of (fold, year) combos. Lets each Optuna trial pay for ~15
    fits instead of 56, with the same 15 every trial so configs are compared
    on an even footing."""
    preds = pd.Series(index=df.index, dtype=float)
    for fold_val, year_val in combos:
        is_held_out = (df[config.FOLD_COL] == fold_val) & (df[config.YEAR_COL] == year_val)
        if not is_held_out.any():
            continue
        train_rows = df[(df[config.FOLD_COL] != fold_val) & (df[config.YEAR_COL] != year_val)]
        target_rows = df[is_held_out]
        preds.loc[target_rows.index] = fit_predict(train_rows, target_rows)
    return preds


def make_catboost_model(params):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(
        iterations=params["iterations"],
        learning_rate=params["learning_rate"],
        depth=params["depth"],
        l2_leaf_reg=params["l2_leaf_reg"],
        bootstrap_type="Bernoulli",  # needed so `subsample` is a valid param
        subsample=params["subsample"],
        colsample_bylevel=params["colsample_bylevel"],
        min_data_in_leaf=params["min_data_in_leaf"],
        random_seed=SEED,
        verbose=False,
    )


def fit_predict_catboost(train_rows, target_rows, feat_cols, params):
    y = np.log(train_rows[config.TARGET_COL] + OFFSET)
    m = make_catboost_model(params).fit(train_rows[feat_cols], y)
    smear = np.mean(np.exp(y - m.predict(train_rows[feat_cols])))
    pred = np.exp(m.predict(target_rows[feat_cols])) * smear - OFFSET
    return np.maximum(pred, 0)


def objective(trial, train, feat_cols, subset_combos):
    params = dict(
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        depth=trial.suggest_int("depth", 4, 10),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bylevel=trial.suggest_float("colsample_bylevel", 0.5, 1.0),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 10, 80),
        iterations=trial.suggest_int("iterations", 300, 900, step=100),
    )

    def _fp(train_rows, target_rows):
        return fit_predict_catboost(train_rows, target_rows, feat_cols, params)

    preds = cv_new_year_area_subset(train, _fp, subset_combos)
    mask = preds.notna()
    rmse = float(np.sqrt(np.mean((train.loc[mask, config.TARGET_COL] - preds[mask]) ** 2)))
    return rmse


def main():
    _log("Loading data...")
    train = data_loading.load_train()
    fd = data_loading.load_feature_dictionary()
    feat_cols = data_loading.feature_columns(fd)

    all_combos = _all_fold_year_combos(train)
    rng = np.random.default_rng(SEED)
    subset_idx = rng.choice(len(all_combos), size=N_SUBSET_COMBOS, replace=False)
    subset_combos = [all_combos[i] for i in sorted(subset_idx)]
    _log(f"Using {len(subset_combos)} of {len(all_combos)} fold x year combos for tuning.")

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    _log(f"Starting Optuna search ({N_TRIALS} trials)...")

    def _objective(trial):
        rmse = objective(trial, train, feat_cols, subset_combos)
        _log(f"  trial {trial.number}: rmse={rmse:.3f}")
        return rmse

    study.optimize(_objective, n_trials=N_TRIALS, show_progress_bar=False)

    _log(f"Best RMSE on subset: {study.best_value:.3f}")
    _log(f"Best params: {study.best_params}")

    best_params = study.best_params

    def _fp_best(train_rows, target_rows):
        return fit_predict_catboost(train_rows, target_rows, feat_cols, best_params)

    _log("Re-validating best config on full 56-combo CV...")
    t0 = time.time()
    train["pred_catboost_tuned"] = evaluate.cv_new_year_area(train, _fp_best)
    _log(f"Done in {(time.time() - t0) / 60:.1f} minutes.")

    table = evaluate.tier_table({
        "catboost_tuned": evaluate.evaluate(train, "pred_catboost_tuned"),
    })
    print(table.round(3))

    out_path = config.DATA_PROCESSED / "oof_predictions_catboost_tuned.parquet"
    train[
        ["location_id", "year", "zone", "soum", config.TARGET_COL, "pred_catboost_tuned"]
    ].to_parquet(out_path)
    _log(f"Saved to {out_path}")


if __name__ == "__main__":
    main()