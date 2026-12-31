import numpy as np
import pandas as pd

from mongolia_biomass import config, data_loading, evaluate

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)


def main():
    oof = pd.read_parquet(config.DATA_PROCESSED / "oof_predictions_baseline.parquet")
    preds, tiers = data_loading.load_baselines()
    df = oof.merge(preds, on=["location_id", "year"])

    results = {}
    for alpha in [0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
        df[f"pred_blend_{alpha}"] = (
            alpha * df["pred"] + (1 - alpha) * df["pred_nearest_other_years"]
        )
        results[f"alpha={alpha}"] = evaluate.evaluate(df, f"pred_blend_{alpha}")

    table = evaluate.tier_table(results)
    print(table.round(3))


if __name__ == "__main__":
    main()