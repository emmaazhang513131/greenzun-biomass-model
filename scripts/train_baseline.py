import numpy as np
import pandas as pd

from mongolia_biomass import config, data_loading, evaluate, feature_engineering

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

OFFSET = 10.0
SEED = 2026


def make_model(**kwargs):
    import lightgbm as lgb
    params = dict(
        n_estimators=600, learning_rate=0.03, num_leaves=31,
        min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_lambda=1.0, random_state=SEED, verbose=-1,
    )
    params.update(kwargs)
    return lgb.LGBMRegressor(**params)


def fit_predict(train_rows, target_rows, feat_cols):
    y = np.log(train_rows[config.TARGET_COL] + OFFSET)
    m = make_model().fit(train_rows[feat_cols], y)
    smear = np.mean(np.exp(y - m.predict(train_rows[feat_cols])))
    pred = np.exp(m.predict(target_rows[feat_cols])) * smear - OFFSET
    return np.maximum(pred, 0)


def fit_predict_bias_corrected(train_rows, target_rows, feat_cols):
    y = np.log(train_rows[config.TARGET_COL] + OFFSET)
    m = make_model().fit(train_rows[feat_cols], y)
    smear = np.mean(np.exp(y - m.predict(train_rows[feat_cols])))

    train_pred = np.maximum(np.exp(m.predict(train_rows[feat_cols])) * smear - OFFSET, 0)

    ratio = train_rows[config.TARGET_COL] / np.maximum(train_pred, 1.0)
    ratio = ratio.clip(0.2, 5.0)
    zone_correction = ratio.groupby(train_rows[config.ZONE_COL]).mean()
    global_correction = ratio.mean()

    pred = np.maximum(np.exp(m.predict(target_rows[feat_cols])) * smear - OFFSET, 0)

    correction = target_rows[config.ZONE_COL].map(zone_correction).fillna(global_correction).to_numpy()
    return np.maximum(pred * correction, 0)

def fit_predict_zone_specific(train_rows, target_rows, feat_cols, min_zone_rows=200):
    y_all = np.log(train_rows[config.TARGET_COL] + OFFSET)
    global_model = make_model().fit(train_rows[feat_cols], y_all)
    global_smear = np.mean(np.exp(y_all - global_model.predict(train_rows[feat_cols])))

    zone_models = {}
    for z, group in train_rows.groupby(config.ZONE_COL):
        if len(group) < min_zone_rows:
            continue
        y_z = np.log(group[config.TARGET_COL] + OFFSET)
        m = make_model().fit(group[feat_cols], y_z)
        smear = np.mean(np.exp(y_z - m.predict(group[feat_cols])))
        zone_models[z] = (m, smear)

    pred = np.full(len(target_rows), np.nan)
    target_zones = target_rows[config.ZONE_COL]

    has_zone_model = target_zones.isin(zone_models.keys()).to_numpy()
    if (~has_zone_model).any():
        rows = target_rows.loc[~has_zone_model, feat_cols]
        pred[~has_zone_model] = np.exp(global_model.predict(rows)) * global_smear - OFFSET

    for z, (m, smear) in zone_models.items():
        mask = (target_zones == z).to_numpy()
        if mask.any():
            rows = target_rows.loc[mask, feat_cols]
            pred[mask] = np.exp(m.predict(rows)) * smear - OFFSET

    return np.maximum(pred, 0)


def main():
    train = data_loading.load_train()
    train = feature_engineering.engineer_features(train)

    fd = data_loading.load_feature_dictionary()
    feat_cols = data_loading.feature_columns(fd)
    feat_cols_engineered = feat_cols + feature_engineering.new_feature_columns()

    def _fp(train_rows, target_rows):
        return fit_predict(train_rows, target_rows, feat_cols)

    def _fp_engineered(train_rows, target_rows):
        return fit_predict(train_rows, target_rows, feat_cols_engineered)

    train["pred"] = evaluate.cv_new_year_area(train, _fp)
    train["pred_engineered"] = evaluate.cv_new_year_area(train, _fp_engineered)

    preds, tiers = data_loading.load_baselines()
    df = train.merge(preds, on=["location_id", "year"])

    table = evaluate.tier_table({
        "mine": evaluate.evaluate(train, "pred"),
        "mine_engineered": evaluate.evaluate(train, "pred_engineered"),
        "ours_lightgbm_all": evaluate.evaluate(df, "pred_lightgbm_all"),
        "nearest_other_years": evaluate.evaluate(df, "pred_nearest_other_years"),
    })
    print(table.round(3))

    train[
        ["location_id", "year", "zone", "soum", config.TARGET_COL, "pred", "pred_engineered"]
    ].to_parquet(config.DATA_PROCESSED / "oof_predictions_baseline.parquet")


if __name__ == "__main__":
    main()