"""Validation and scoring for biomass-model-input. Needs only numpy and pandas.

Every model, ours or yours, is validated with the same splits and scored by the same code, so results
compare directly.

The task (README, "The task"): estimate this year's biomass at places with no field plot, from satellite
and weather only, with no field data from that year. So the main validation holds out a year AND an area
together: the model never sees the test year anywhere, nor the test area in any year.

    from evaluate import cv_new_year_area, evaluate, tier_table

    def fit_predict(train_rows, target_rows):          # your model: fit on train_rows, return kg/ha
        ...
    train["pred"] = cv_new_year_area(train, fit_predict)
    print(tier_table({"mine": evaluate(train, "pred")}))

Splits
    cv_new_year_area(df, fit_predict)   main. Each (spatial fold, year) is predicted by a model trained on the
                                        other folds in the other years: 4 folds x 14 years = 56 fits
    cv_new_area(df, fit_predict)        secondary. Holds out the fold in all years, but trains on the
                                        other folds in the same year: optimistic for our task
    predict_new_years(train, target, fit_predict)
                                        for the locked test and ALAGAC: each year of `target` is predicted
                                        by a model trained on `train` without that year

Scoring: evaluate(df, pred_col) needs columns location_id, year, zone, soum, obs (kg/ha) and pred_col
(kg/ha; negatives are clipped to 0). Rows with a missing prediction are dropped and counted.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

ZONES = ["Forest Steppe", "Steppe", "Desert Steppe", "Desert", "High Mountain"]
GROUP_MIN_PLOTS = 3          # decision scale: a soum-year average needs at least this many plots
SEED = 2026

# National shares of load classes, winter-spring 2026-27 (IRIMHE): used to simulate true loads (tier 3)
LOAD_CLASSES = [(0.0, 0.5, 0.323), (0.5, 1.0, 0.205), (1.0, 3.0, 0.298), (3.0, 5.0, 0.083), (5.0, 10.0, 0.091)]

FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


# ---- splits ---------------------------------------------------------------------------------------------
def cv_new_year_area(df: pd.DataFrame, fit_predict: FitPredict, fold_col: str = "fold_50km") -> np.ndarray:
    """Main validation: predict each (fold, year) from the other folds in the other years."""
    pred = np.full(len(df), np.nan)
    folds, years = df[fold_col].to_numpy(), df.year.to_numpy()
    for k in np.unique(folds):
        for y in np.unique(years):
            test = (folds == k) & (years == y)
            if test.any():
                train = (folds != k) & (years != y)
                pred[test] = fit_predict(df[train], df[test])
    return pred


def cv_new_area(df: pd.DataFrame, fit_predict: FitPredict, fold_col: str = "fold_50km") -> np.ndarray:
    """Secondary: predict each fold from the other folds, all years (the model knows the test year)."""
    pred = np.full(len(df), np.nan)
    folds = df[fold_col].to_numpy()
    for k in np.unique(folds):
        test = folds == k
        pred[test] = fit_predict(df[~test], df[test])
    return pred


def predict_new_years(train: pd.DataFrame, target: pd.DataFrame, fit_predict: FitPredict) -> np.ndarray:
    """Predict each year of `target` with a model trained on `train` without that year."""
    pred = np.full(len(target), np.nan)
    for y in np.unique(target.year):
        rows = (target.year == y).to_numpy()
        pred[rows] = fit_predict(train[train.year != y], target[rows])
    return pred


# ---- scoring --------------------------------------------------------------------------------------------
def _rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def _load_class(load):
    return np.digitize(load, [0.5, 1.0, 3.0, 5.0])


def _simulated_class_agreement(obs, pred, reps=20):
    """Share of cases where a yield error leaves the load class unchanged (and within one class).

    True load L is drawn per case from the national class shares (log-uniform within a class).
    Carrying capacity is proportional to yield, so the load implied by the prediction is L * obs / pred.
    """
    rng = np.random.default_rng(SEED)
    same, within1 = [], []
    for _ in range(reps):
        k = rng.choice(len(LOAD_CLASSES), size=len(obs), p=[c[2] for c in LOAD_CLASSES])
        lo = np.array([max(LOAD_CLASSES[i][0], 0.05) for i in k])
        hi = np.array([LOAD_CLASSES[i][1] for i in k])
        true = np.exp(rng.uniform(np.log(lo), np.log(hi)))
        implied = true * obs / np.maximum(pred, 1e-6)
        c_t, c_p = _load_class(true), _load_class(implied)
        same.append(np.mean(c_t == c_p)); within1.append(np.mean(np.abs(c_t - c_p) <= 1))
    return float(np.mean(same)), float(np.mean(within1))


def _anomaly(df: pd.DataFrame, unit: str, o: str, p: str, min_years: int = 5):
    """Correlation and sign agreement of year-to-year departures from each unit's own mean."""
    g = df.groupby(unit)
    keep = g[o].transform("size") >= min_years
    a_o = (df[o] - g[o].transform("mean"))[keep]
    a_p = (df[p] - g[p].transform("mean"))[keep]
    return float(np.corrcoef(a_o, a_p)[0, 1]), float(np.mean(np.sign(a_o) == np.sign(a_p)))


def evaluate(df: pd.DataFrame, pred_col: str, group_col: str = "soum",
             min_plots: int = GROUP_MIN_PLOTS) -> dict:
    """Scores for predictions in df[pred_col] against df.obs (kg/ha), at plot and soum-year level."""
    d = df[df[pred_col].notna()].copy()
    o, pr = d.obs.to_numpy(), np.maximum(d[pred_col].to_numpy(), 0)
    d["pr"] = pr
    r = {"n": len(d), "n_dropped": int(len(df) - len(d))}

    # plot level
    r["rmse_kg_ha"] = _rmse(o - pr)
    r["rel_rmse"] = r["rmse_kg_ha"] / o.mean()
    r["r2"] = 1 - np.sum((o - pr) ** 2) / np.sum((o - o.mean()) ** 2)
    r["bias_pct"] = (pr.mean() - o.mean()) / o.mean()
    r["spearman"] = float(pd.Series(o).corr(pd.Series(pr), method="spearman"))
    ratio = pr / o
    r["within_x2"] = float(np.mean((ratio >= 0.5) & (ratio <= 2)))
    for z in ZONES:
        m = (d.zone == z).to_numpy()
        if m.sum() >= 50:
            r[f"rel_rmse_{z}"] = _rmse(o[m] - pr[m]) / o[m].mean()
            r[f"bias_pct_{z}"] = (pr[m].mean() - o[m].mean()) / o[m].mean()
    r["anomaly_corr"], r["anomaly_sign_agree"] = _anomaly(d, "location_id", "obs", "pr")

    # decision scale: soum-year averages of plots (soum-years with >= min_plots plots)
    agg = d.groupby([group_col, "year"]).agg(n=("obs", "size"), o=("obs", "mean"), p=("pr", "mean")).reset_index()
    agg = agg[agg.n >= min_plots]
    ae = np.abs(agg.p - agg.o) / agg.o
    r["n_groups"] = len(agg)
    r["group_median_abs_err"] = float(ae.median())
    r["group_within_25pct"] = float(np.mean(ae <= 0.25))
    r["group_spearman"] = float(agg.o.corr(agg.p, method="spearman"))
    r["group_anomaly_corr"], r["group_anomaly_sign_agree"] = _anomaly(agg, group_col, "o", "p")
    r["load_same_group"], r["load_within1_group"] = _simulated_class_agreement(agg.o.to_numpy(), agg.p.to_numpy())
    return r


TIERS = {   # metric: (tier, pass if, threshold)
    "r2": (2, ">=", 0.6),
    "rel_rmse": (2, "<=", 0.5),
    "anomaly_corr": (2, ">=", 0.5),
    "group_median_abs_err": (3, "<=", 0.25),
    "group_anomaly_sign_agree": (3, ">=", 0.75),
    "load_same_group": (3, ">=", 0.7),
    "load_within1_group": (3, ">=", 0.95),
}

METRICS = ["n", "rmse_kg_ha", "rel_rmse", "r2", "bias_pct", "spearman", "within_x2"] \
    + [f"rel_rmse_{z}" for z in ZONES] + [f"bias_pct_{z}" for z in ZONES] \
    + ["anomaly_corr", "anomaly_sign_agree", "n_groups", "group_median_abs_err", "group_within_25pct",
       "group_spearman", "group_anomaly_corr", "group_anomaly_sign_agree", "load_same_group", "load_within1_group"]


def tier_table(results: dict[str, dict]) -> pd.DataFrame:
    """One row per metric, one column per method, plus the pass mark. group_* rows are soum-year averages."""
    t = pd.DataFrame({k: [v.get(m, np.nan) for m in METRICS] for k, v in results.items()}, index=METRICS)
    t.insert(0, "pass_mark", [f"tier {TIERS[m][0]}: {TIERS[m][1]} {TIERS[m][2]}" if m in TIERS else ""
                              for m in METRICS])
    return t
