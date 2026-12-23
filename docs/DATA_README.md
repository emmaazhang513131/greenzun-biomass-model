# biomass-model-input v1

Data, validation and baselines for building a **pasture biomass model for Mongolia** (Project 2). Use any
kind of model. Read "The task" and "How we test it" first: they define what a good result means.

Built 11 Dec 2026 by `gz-research/model-input/biomass/build_v1.py`. Background: `gz-research/studies/biomass-baseline/`.

## The task

**The product.** Each year, a map of mid-August pasture biomass (kg/ha) for all of Mongolia's rangeland,
at 250 m, made from **that year's satellite and weather data only**. Averaged per soum or bag, it feeds
the official carrying-capacity calculation, which turns August yield into livestock capacity for the
coming winter and spring.

**The prediction.** For a place and a year: features (greenness, weather, bare soil, all from satellite or
reanalysis) → biomass in kg/ha. The model learns from NAMEM clipped plots of past years (2007–2020).

**What we can't assume.** We can't count on field data from the map's year. So the model must work for a
year it has never seen, at places without a plot.

**Why it matters.** Today one clipping site stands for a whole bag, and 636 of 1,845 bags have no site at
all. A map that is good enough would give every bag and soum an estimate.

**Not the task:** forecasting next year (a different product), or interpolating between this year's plots
(needs field data we won't have).

**The labels.** NAMEM plots are grazed, so `obs` is the standing biomass left after grazing, the same grass
the satellite sees. A clipped plot is a few square metres, while a pixel is 250 m: even a perfect map would
disagree with single plots (see "How good can it get?").

## How we test it

**Main validation: new year and new area.** Each 50 km spatial fold in each year is predicted by a model
trained on the other folds in the other years (4 folds × 14 years = 56 fits). The model never sees the
test year anywhere, nor the test area in any year: as for a real map. `evaluate.cv_new_year_area` does
this, so everyone uses identical splits.

**Decision scale: soums.** Grazing decisions are made per soum and bag. Scores are reported for single
plots and for **soum-year averages** (soums with at least 3 plots that year; `group_*` in the tables).
Bags hold about one plot each, so bag averages can't be checked against field data.

**What each baseline answers**

| Baseline | Question it answers |
|---|---|
| `nearest_other_years` | **The one to beat.** The nearest plot outside the test area, averaged over other years: the best simple guess without this year's field data. Does the model beat it? |
| `nearest_this_year` | **Reference, not a competitor.** The nearest plot outside the test area in the same year. It needs field data from the map's year, which we won't have. How much would that data add? |
| `simple_linear` | Is a complex model needed? 6 features, linear on log biomass |
| `lightgbm_all` | Our best model, all 70 features. The starter notebook reproduces it |
| `lightgbm_without_bare_dry` | Do the bare-soil and dry-matter features help? |
| `lightgbm_all_new_area_only` | How much does knowing the year help? The same model, trained on the test year elsewhere. **Optimistic: not the task's score** |

**What the validation can't tell us**

- **Places unlike any plot** (sand, high mountains, remote areas). Plots aren't a random sample of the
  country, and scores only cover places that resemble some plot.
- **Accuracy at bag level**, for lack of field data per bag.

## Results so far (main validation on train)

| | Plot RMSE (kg/ha) | Plot rank corr. | Year-to-year corr.¹ | Soum-year median error | Soum-year rank corr. | Soum-year year-to-year corr.¹ |
|---|---|---|---|---|---|---|
| **Baseline to beat:** `nearest_other_years` | 381 | 0.47 | — | 47% | 0.60 | — |
| `simple_linear` | 362 | 0.58 | 0.27 | 46% | 0.68 | 0.39 |
| `lightgbm_without_bare_dry` | 339 | 0.63 | 0.31 | 38% | 0.76 | 0.45 |
| **`lightgbm_all`** | **341** | **0.63** | **0.30** | **38%** | **0.75** | **0.44** |
| *Reference:* `nearest_this_year` | 419 | 0.58 | 0.32 | 28% | 0.82 | 0.64 |
| *Optimistic:* `lightgbm_all_new_area_only` | 323 | 0.68 | 0.44 | 33% | 0.81 | 0.63 |

¹ Correlation of each plot's (or soum's) departures from its own average: does the model see good and bad
years? Not defined for `nearest_other_years`, which by construction leaves the test year out.

Full table, with zones, bias and the tier pass marks: `baselines_dev_tiers.csv`.

**Reading:**

- **The model beats the baseline clearly:** 11% lower plot error, soum-year error 38% vs 47%.
- **It's far from the pass marks** (tier 3: soum-year error ≤ 25%).
- **Its weak spot is the year-to-year signal** (0.30 at plots, 0.44 at soums). Field data from the same year
  would give 0.64 at soums. Knowing the year (the optimistic row) gives 0.63. Most of the remaining gap
  is about **seeing this year's conditions**.
- **Bare-soil and dry-matter features don't help** our LightGBM (339 vs 341).
- **Sparse plots are over-predicted and rich ones under-predicted** (pulled towards the middle). Overall,
  our log-scale models predict about 13% low.

**How good can it get?** Two plots within 5 km of each other in the same year agree only to rank
correlation 0.65. Clipping noise and very local differences limit any map. The tier pass marks came from
published studies and may be out of reach with this field data.

## Files

| File | Rows | Contents |
|---|---|---|
| `train.parquet` | 13,797 plot-years (1,189 plots, 2007–2020) | Target `obs`, 70 features, IDs, folds, soum and bag codes |
| `test_features.parquet` | 3,539 plot-years (299 plots) | Same, **without the target**: the locked test |
| `alagac_2022_features.parquet` | 4,397 stations, 2022 | Same, without the target: an independent second check |
| `feature_dictionary.csv` | one row per column | Meaning, unit, source, share missing, and **allowed as feature: yes / no** |
| `baselines_dev_predictions.csv`, `baselines_dev_tiers.csv` | | Our baselines' predictions and scores on train (main validation) |
| `evaluate.py` | | Validation splits and scoring (numpy + pandas). Use it so your numbers compare with ours |
| `starter.ipynb` | | Main validation, our baseline reproduced, diagnostics, submission |
| `qc_report.txt`, `BUILD_INFO.txt` | | Checks run at build time; inputs and versions |

## Your workflow

1. **Set up.** Read this file and `feature_dictionary.csv`. You need Python with pandas, numpy, pyarrow;
   for the starter also lightgbm and scikit-learn.
2. **Reproduce our baseline.** Run `starter.ipynb` from this folder. It checks that you get our
   `lightgbm_all` score. If not, fix the setup first.
3. **Develop.** Loop: idea → `cv_new_year_area` → `evaluate` → compare with `lightgbm_all` and
   `nearest_other_years`. For models worth keeping, also run the 100 km folds (the starter's extra checks):
   a gain that disappears there isn't real. Keep notes for "What we want to learn".
4. **Choose a final model by the main validation only**, never by test results.
5. **Submit.** Predict the locked test and ALAGAC **year by year, each with a model trained on all of train
   except that year** (`predict_new_years`; the starter's last cell). Send both CSVs and your note.
6. **The dataset owner scores it once** and sends back the full table next to our baselines.
7. **Next version:** same rows, folds and locked test, with new columns. Repeat from step 3.

**Ask instead of working around.** A new data source, a suspicious target value, or a question about the
rules changes the dataset. The change goes into the build script as a new version, so the locked test
stays valid.

## What we want to learn

Each round should answer these questions. Together they lead to a verdict on Project 2.

1. **Which features carry signal?** Ablations (remove a group, refit) say more than importance plots.
2. **Which models do well?** Is a gain from the model or from tuning? Compare with a tuned simple model.
3. **Where does improvement come from?** This decides the next version. Above all: **what improves the
   year-to-year signal?**
   - **Timing:** the exact survey dates, season shape, last year's growth.
   - **Specific indices:** NDVI, MSAVI, EVI; red-edge (Sentinel-2 only).
   - **Finer resolution:** 30 m Landsat (v2), 10 m Sentinel-2. Sentinel-2 starts in 2017, so it overlaps
     only 4 years of NAMEM data.
   - **The place:** terrain, soil, land cover (v3). These are static, so they can't help the year-to-year
     signal.
   - **The labels:** suspicious values, or clipping noise treated explicitly.
   - **The model:** target transform, losses, models per zone, ensembles.
   - **Others**, e.g. livestock numbers per soum and year (census; known for every pixel at soum level).
4. **How close to the ceiling?** If the best models stall near rank correlation 0.65 at plots, the limit is
   the labels, not the features or the model.
5. **Where and when does it fail?** By zone, biomass level, dry or wet year.
6. **Can it say when it's unsure?** Prediction intervals, and whether they hold (does an 80% interval
   contain about 80% of plots?).

**Report each round** in a short note: what was tried; main validation at 50 km and 100 km; ablations;
where it fails; one recommendation for the next version.

**Verdict.** Rounds repeat until a stop rule is met: two versions in a row improve soum-year error by less
than 2 percentage points, or results reach the noise ceiling (question 4). Then one of:

| Verdict | Meaning |
|---|---|
| **Usable** | At soum level, in the main zones: passes tier 3 and clearly beats `nearest_other_years` |
| **Usable with limits** | Usable for a narrower purpose: some zones only, soum averages only, or above/below normal only. Write down the limits |
| **Abandon** | No version beats `nearest_other_years` at soum level by a margin worth maintaining a model for |

The team agrees the exact thresholds before the verdict round.

## Target

`obs`: clipped above-ground biomass in kg/ha from the NAMEM plot network (official method), 2007–2020
(gz-datasets `biomass` v1). Excluded: 25 rows without a value and 791 values copied from the plot's
previous year. Median 250 kg/ha, mean 378, max 3,000: strongly right-skewed. A log scale works well.
Each plot appears in up to 14 years.

## Features (70, all allowed)

| Kind | Count | Examples |
|---|---|---|
| This year, greenness (MODIS 250 m) | 9 | `ndvi_peak`, `ndvi_survey`, `msavi_survey`, `moist_survey`, `ndvi_season_mean` |
| This year, weather (ERA5-Land, ~11 km), up to 10 Aug | 18 | `rain_season_mm`, `soilw_midsummer`, `vpd_midsummer_kpa`, `swe_winter_max_mm` |
| This year, bare soil and dry matter (MODIS 250 m and 500 m) | 21 | `bsi16_spring`, `ndti_survey`, `dfi_survey`, `bsi21_survey`, `refl_swir2_survey` |
| Last year (`_prev`) | 6 | `ndvi_peak_prev`, `rain_season_mm_prev` |
| Long-term at the location, 2000–2025 (`lt_`) | 13 | `lt_ndvi_peak_mean`, `lt_rain_season_mm_std` |
| This year vs long-term (`anom_`) | 3 | `anom_ndvi_survey`, `anom_rain_season_mm` |

Each feature's source set, meaning, unit and formula are in `feature_dictionary.csv`.

- **`_survey` columns** hold the row's survey window: 11–20 Aug for NAMEM, 1–10 Aug for ALAGAC. A model
  trained here applies to ALAGAC unchanged.
- **`_spring` columns** (15 Apr–31 May, before green-up) show bare soil and last year's dead material best.
- **Missing values** are rare (under 1%). Leave them as NaN or impute.
- **You may engineer new features** from these columns (ratios, interactions, anomalies).

## Rules

A feature must be computable **the same way for every pixel in every year**, or the model can't make a map.
These columns are in the table for grouping, scoring and maps, but are **not** features:

- `lon`, `lat`: they let a model memorise places instead of learning from land and weather.
- `year`: a trend in year doesn't transfer to a new year.
- `zone`: a field survey attribute, not known for every pixel (missing for 608 rows). For reporting by zone.
- `soum`, `bag`, `location_id`, `plot_id`, block and fold IDs, `flag_*`.
- Other plots' measured biomass (neighbours, kriging). It needs field data from the map's year.

For another data source (Landsat, land cover, livestock, …), ask: it must be added for the locked test and
ALAGAC rows too, and meet the same rule.

## The locked test

`test_features.parquet` is one 50 km fold (fold 2), chosen by a fixed rule before any model was fitted.
Its zone mix and mean biomass match the whole dataset. Its labels are kept back.

For a **final** model: predict it, and ALAGAC, with `predict_new_years` (each year from a model trained on
all of train except that year). Send two CSVs with columns `location_id, year, pred` (kg/ha) and your note,
including that you used `predict_new_years`; the scoring can't check this. Each final model is scored once,
and every scoring is logged.

**ALAGAC 2022** is a different programme and method, with values about 2× NAMEM's scale. It's scored on rank
correlation only (ours: 0.72). Never train on it.

## Known issues

- `zone` is missing for 608 rows (452 train, 156 test): they count in overall scores, not in zone scores.
- High mountain has only 77 plot-years in train and 13 in test: zone scores there are unreliable.
- `ndvi_peak` uses composites up to 31 Aug, partly after the survey. It describes the season and is
  computable for every pixel, so it's allowed.
- Long-term (`lt_`) features use all years 2000–2025, including years after the row's. They are satellite
  and weather only, never biomass, and a map would compute them the same way.
- **Bare soil and dry-matter features exist only at the field locations** (NAMEM plots 2007–2020, ALAGAC
  stations 2022). A countrywide run waits until they prove useful; without it they can't go into a map.
- The 500 m bare-soil bands read the daily MCD43A4 product on a few days per window (3 in spring, 1 per
  August window). Each day is a 16-day retrieval, so it stands for its window.
- `flag_over_max` and `flag_unit_suspect` are 0 in every row of v1.

## Versions

v1 uses `yearly-modis` v1, `yearly-weather` v1 and `yearly-bare-dry` v1 (field locations only). Later versions
keep the same rows, folds and locked test and add columns: `land-context` (land cover, Landsat 30 m) in v2;
site features (terrain, soil, natural zone map) in v3. Scores across versions compare directly.

**Planned: in-season forecast.** A later version may add feature sets cut off at an issue date (as of
30 June, as of 31 July), to forecast August biomass earlier in the season. The target, rows, folds and
locked test stay the same. Plan: `studies/biomass-baseline/README.md`, step 06.

## For the owner (not part of the handover)

```bash
uv run python model-input/biomass/build_v1.py          # rebuilds v1/ and v1_locked/ (~15 min)
uv run python model-input/biomass/score_locked.py --name "<model>" --test preds.csv --alagac preds_alagac.csv
```

Share only `<data_root>/greenzun/data/05_model_input/biomass/v1/`. **Never share `v1_locked/`** (test labels,
ALAGAC labels, baseline test scores, scoring log).
