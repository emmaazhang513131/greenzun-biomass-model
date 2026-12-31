# Greenzun Labs — Pasture Biomass Model (Mongolia)

Predicts pasture biomass (kg/ha, air-dry) at unsurveyed locations/years from satellite and
weather features only — no field data from the target year or area. Validated with a strict
spatiotemporal cross-validation scheme (new year + new 50 km spatial block, simultaneously) that
mirrors the real task: estimating biomass where and when no ground truth exists.

## Why this matters

Herders, planners, and insurers all need to answer one question: how much forage does each
district have this year? Satellites can't weigh grass directly — they only see how green
vegetation is, when it greens up, and how that compares with the rain and heat behind it. This
model learns the link between those satellite signals and measured biomass (from thousands of
plots that field crews clipped, dried, and weighed by hand), then estimates forage for every
cell of the national grid, including areas no field crew can reach.

Biomass is the input to a further derived metric, carrying capacity — how many animals, in
standard sheep units, a district's pasture can support without being grazed past recovery — which
is the figure that actually informs grazing and livestock decisions. So the accuracy of this
biomass model directly determines the quality of that downstream decision-making tool.


## Final model

**Tuned CatBoost blended with a distance-weighted k=5 nearest-neighbor baseline** (alpha=0.75
weight on CatBoost, 0.25 on the nearest-neighbor component).

| | RMSE (kg/ha) | r² | rel_rmse | bias_pct |
|---|---|---|---|---|
| Greenzun's own baseline (`lightgbm_all`) | 340.9 | 0.284 | 0.901 | -0.134 |
| `nearest_other_years` baseline | — | 0.105 | 1.008 | — |
| **This model** | **330.5** | **0.327** | **0.874** | **-0.017** |

- **~3% lower RMSE**, **~15% relative improvement in r²**, and bias cut from -13.4% to -1.7%
  versus Greenzun's own LightGBM baseline.
- **~3x better r²** than `nearest_other_years`, the baseline representing what's achievable with
  zero field data from the target year.
- Still well short of the rubric's tier 2 bar (r²≥0.6, rel_rmse≤0.5) — this is a validated
  incremental improvement, not a tier-clearing model. See "What we tried" below for why closing
  that gap further likely requires richer inputs (raw imagery, SAR, denser ground truth) rather
  than more modeling effort on the existing feature set.

Final predictions were generated once via `predict_new_years` (train on all years except the
target year), per the project's scoring rule, and submitted as `submission_test.csv` and
`submission_alagac_2022.csv`.

## How we got here

1. **Reproduced Greenzun's own baseline exactly** (RMSE/r²/rel_rmse matched to 3 decimals) before
   attempting any changes, to confirm the pipeline (data loading, feature set, CV scheme,
   log-target + Duan's smearing back-transform) was correct.
2. **Compared model families** (LightGBM, CatBoost, XGBoost, a PyTorch MLP) under identical CV —
   CatBoost won on every metric.
3. **Hyperparameter-tuned CatBoost** via Optuna (30 trials on a fixed 15-of-56 fold×year subset
   for speed, re-validated on the full 56-combo CV) — further improved RMSE, r², and bias.
4. **Ensembled** the tuned CatBoost with a self-reimplemented, curvature-corrected nearest-neighbor
   baseline (since Greenzun's own `nearest_other_years` predictions don't exist for the locked
   test set). Swept both the neighbor count (k) and the blend weight (alpha) jointly — k≥3 beat
   k=1 modestly; k=3 through k=10 were statistically indistinguishable from each other. Picked
   k=5, alpha=0.75 as a robust, non-overfit choice from the flat part of that grid.
5. **Re-tested feature engineering against the final tuned model** (not just the original
   baseline) before locking it in, since the winning model had changed since the first test.

## What we tried and ruled out (documented negative results)

- **Bias correction** (per-zone ratio correction): caused a catastrophic blowup from near-zero
  denominators in sparse zones; fixed the blowup but the corrected version still showed no net
  benefit — training-set residuals don't honestly reflect true out-of-fold bias.
- **Zone-specific models** (one LightGBM per zone): worse on every metric, including in the zone
  it was meant to help — splitting training data by zone starves each model of data, and `zone`
  isn't even an allowed input feature, so trees already capture zone-conditional interactions
  implicitly via the allowed features.
- **Feature engineering** (11 engineered features: momentum/change features, z-scored anomalies,
  an aridity proxy, soil moisture depletion, bare-soil change): negligible/wash against both
  untuned LightGBM and tuned CatBoost. Trees already capture these interactions implicitly from
  the raw features.
- **A PyTorch MLP**: with proper mini-batch training, converges to a sane but uncompetitive result
  (worse than all three tree models) — consistent with the broader ML literature that gradient-
  boosted trees reliably outperform plain MLPs on tabular data at this scale.

## Repo structure

```
src/mongolia_biomass/
  config.py              paths, column names, constants
  data_loading.py         load train/test/feature-dictionary/baselines
  evaluate.py             Greenzun's provided CV + scoring code (verbatim)
  feature_engineering.py  the 11 engineered features tested (ruled out)
  baselines.py            self-reimplemented, curvature-corrected k-NN baseline

scripts/
  train_baseline.py              initial baseline reproduction + early experiments
  model_family_comparison.py     LightGBM vs CatBoost vs XGBoost vs MLP
  tune_catboost_optuna.py        Optuna hyperparameter search for CatBoost
  sweep_k_alpha.py                joint k x alpha grid for the ensemble
  test_features_catboost.py      engineered-feature re-test against tuned CatBoost
  final_submission.py            one-shot locked-test + ALAGAC predictions

data/
  raw/        original Greenzun-provided files (train.parquet, feature_dictionary.csv, etc.)
  interim/    intermediate artifacts
  processed/  OOF predictions, sweep results, final submission CSVs
```

## Setup

```bash
pip install -e .
pip install lightgbm catboost xgboost torch optuna
```
