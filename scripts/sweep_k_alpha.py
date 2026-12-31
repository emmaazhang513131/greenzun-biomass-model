import time

import numpy as np
import pandas as pd

from mongolia_biomass import baselines, config, data_loading, evaluate

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

K_VALUES = [1, 3, 5, 7, 10]
ALPHA_VALUES = [0.0, 0.25, 0.5, 0.65, 0.75, 0.85, 0.9, 1.0]


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    _log("Loading data...")
    train = data_loading.load_train()

    _log("Loading tuned CatBoost OOF predictions...")
    catboost_oof = pd.read_parquet(config.DATA_PROCESSED / "oof_predictions_catboost_tuned.parquet")
    train = train.merge(
        catboost_oof[["location_id", "year", "pred_catboost_tuned"]],
        on=["location_id", "year"],
        how="left",
    )

    # compute nearest-neighbor predictions once per k (cheap -- no model fit,
    # just a KDTree query per fold), then reuse them for every alpha
    nn_preds = {}
    for k in K_VALUES:
        _log(f"Computing nearest-neighbor predictions for k={k}...")

        def _fp(train_rows, target_rows, k=k):
            return baselines.fit_predict_nearest_other_years(train_rows, target_rows, k=k, weighted=True)

        nn_preds[k] = evaluate.cv_new_year_area(train, _fp)
        _log(f"  done.")

    results = {}
    for k in K_VALUES:
        train[f"pred_nn_k{k}"] = nn_preds[k]
        for alpha in ALPHA_VALUES:
            col = f"pred_blend_k{k}_a{alpha}"
            train[col] = alpha * train["pred_catboost_tuned"] + (1 - alpha) * train[f"pred_nn_k{k}"]
            results[f"k={k}, alpha={alpha}"] = evaluate.evaluate(train, col)

    table = evaluate.tier_table(results)
    print(table.round(3))

    out_path = config.DATA_PROCESSED / "k_alpha_sweep_results.csv"
    table.to_csv(out_path)
    _log(f"Saved full sweep table to {out_path}")


if __name__ == "__main__":
    main()
