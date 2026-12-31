import time

import numpy as np
import pandas as pd

from mongolia_biomass import config, data_loading, evaluate, feature_engineering

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

OFFSET = 10.0
SEED = 2026

# best params found by the Optuna search (trial 11)
BEST_PARAMS = dict(
    learning_rate=0.01294275638647537,
    depth=5,
    l2_leaf_reg=2.1934955228416504,
    subsample=0.5455086148362924,
    colsample_bylevel=0.8934204078071504,
    min_data_in_leaf=61,
    iterations=900,
)


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_catboost_model():
    from catboost import CatBoostRegressor
    return CatBoostRegressor(
        iterations=BEST_PARAMS["iterations"],
        learning_rate=BEST_PARAMS["learning_rate"],
        depth=BEST_PARAMS["depth"],
        l2_leaf_reg=BEST_PARAMS["l2_leaf_reg"],
        bootstrap_type="Bernoulli",
        subsample=BEST_PARAMS["subsample"],
        colsample_bylevel=BEST_PARAMS["colsample_bylevel"],
        min_data_in_leaf=BEST_PARAMS["min_data_in_leaf"],
        random_seed=SEED,
        verbose=False,
    )


def fit_predict_catboost(train_rows, target_rows, feat_cols):
    y = np.log(train_rows[config.TARGET_COL] + OFFSET)
    m = make_catboost_model().fit(train_rows[feat_cols], y)
    smear = np.mean(np.exp(y - m.predict(train_rows[feat_cols])))
    pred = np.exp(m.predict(target_rows[feat_cols])) * smear - OFFSET
    return np.maximum(pred, 0)


def main():
    _log("Loading data...")
    train = data_loading.load_train()
    fd = data_loading.load_feature_dictionary()
    base_feat_cols = data_loading.feature_columns(fd)

    _log("Engineering extra features...")
    train_fe = feature_engineering.engineer_features(train)
    extra_cols = feature_engineering.new_feature_columns()
    fe_feat_cols = base_feat_cols + extra_cols
    _log(f"Base features: {len(base_feat_cols)}, with engineered: {len(fe_feat_cols)}")

    def _fp_base(train_rows, target_rows):
        return fit_predict_catboost(train_rows, target_rows, base_feat_cols)

    def _fp_fe(train_rows, target_rows):
        return fit_predict_catboost(train_rows, target_rows, fe_feat_cols)

    _log("Running tuned CatBoost WITHOUT engineered features (56 combos)...")
    t0 = time.time()
    train["pred_base"] = evaluate.cv_new_year_area(train, _fp_base)
    _log(f"  done in {(time.time() - t0) / 60:.1f} min.")

    _log("Running tuned CatBoost WITH engineered features (56 combos)...")
    t0 = time.time()
    train_fe["pred_fe"] = evaluate.cv_new_year_area(train_fe, _fp_fe)
    _log(f"  done in {(time.time() - t0) / 60:.1f} min.")

    table = evaluate.tier_table({
        "catboost_tuned_base": evaluate.evaluate(train, "pred_base"),
        "catboost_tuned_with_engineered": evaluate.evaluate(train_fe, "pred_fe"),
    })
    print(table.round(3))


if __name__ == "__main__":
    main()