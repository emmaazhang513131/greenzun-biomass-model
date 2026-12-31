

import numpy as np
import pandas as pd
 
STD_FLOOR = 1e-3
TEMP_FLOOR_C = 1.0  # avoids dividing by ~0 or a negative number near freezing
 
PREV_PAIRS = [
    # year-over-year change in peak NDVI (vegetation greenness at its max point in the season)
    ("ndvi_peak", "ndvi_peak_prev"),
    # year-over-year change in peak EVI (enhanced vegetation index -- like NDVI but corrects
    # for soil background and atmospheric effects, more reliable in sparser/denser canopies)
    ("evi_peak", "evi_peak_prev"),
    # year-over-year change in the average NDVI across the whole growing season, not just the peak
    ("ndvi_season_mean", "ndvi_season_mean_prev"),
    # year-over-year change in NDVI specifically at the survey date (when the plot was measured)
    ("ndvi_survey", "ndvi_survey_prev"),
    # year-over-year change in total rainfall during the growing season (mm)
    ("rain_season_mm", "rain_season_mm_prev"),
    # year-over-year change in soil water content at midsummer (the driest/most stressed point)
    ("soilw_midsummer", "soilw_midsummer_prev"),
]
 
ZSCORE_PAIRS = [
    # how unusual this year's peak NDVI anomaly is, relative to how much that anomaly
    # normally varies at this location (anomaly / long-term std of the anomaly)
    ("anom_ndvi_peak", "lt_ndvi_peak_std"),
    # same idea, but for the rainfall anomaly instead of NDVI
    ("anom_rain_season_mm", "lt_rain_season_mm_std"),
]
 
 
def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """For each pair above: this_year - last_year, plain subtraction (not a ratio,
    to avoid the division-blowup problem we hit with the bias-correction attempt).
    A positive value means that variable improved/increased versus last year; this
    gives the model a direct "is this plot trending up or down" signal, which a
    single year's snapshot value can't convey on its own."""
    df = df.copy()
    for current, prev in PREV_PAIRS:
        df[f"change_{current}"] = df[current] - df[prev]
    return df
 
 
def add_zscore_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Turns a raw anomaly (this year minus the long-term average) into a
    standardized z-score (anomaly / typical std at that location), so "+20mm of
    rain" means something different -- and is scored accordingly -- at a plot
    that's normally stable versus one that's normally volatile. STD_FLOOR stops
    near-zero std values from exploding the ratio (same risk flagged before the
    ratio-based feature-engineering idea was tried)."""
    df = df.copy()
    for anom_col, std_col in ZSCORE_PAIRS:
        safe_std = np.maximum(df[std_col], STD_FLOOR)
        df[f"z_{anom_col}"] = df[anom_col] / safe_std
    return df
 
 
def add_aridity_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """de Martonne-style aridity index: rain / (temp + 10). Combines rainfall
    and temperature into one compound heat+drought stress signal instead of
    treating them as two independent features -- the literature's main
    critique of using climate variables separately."""
    df = df.copy()
    safe_denom = np.maximum(df["temp_spring_c"] + 10, TEMP_FLOOR_C)
    df["aridity_proxy"] = df["rain_season_mm"] / safe_denom
    return df
 
 
def add_soil_moisture_depletion(df: pd.DataFrame) -> pd.DataFrame:
    """How much the soil dried out over the growing season (a drought
    progression signal) rather than a single midsummer snapshot."""
    df = df.copy()
    df["soil_moisture_depletion"] = df["soilw_may_end"] - df["soilw_midsummer"]
    return df
 
 
def add_bare_soil_change(df: pd.DataFrame) -> pd.DataFrame:
    """Spring-to-survey change in bare-soil index -- how much the land
    greened up / covered over the season. Parallel to the existing
    ndvi_early_ratio feature, but for the bare-dry index instead of NDVI."""
    df = df.copy()
    df["bare_soil_change"] = df["bsi16_survey"] - df["bsi16_spring"]
    return df
 
 
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_momentum_features(df)
    df = add_zscore_anomalies(df)
    df = add_aridity_proxy(df)
    df = add_soil_moisture_depletion(df)
    df = add_bare_soil_change(df)
    return df
 
 
def new_feature_columns() -> list[str]:
    cols = [f"change_{current}" for current, _ in PREV_PAIRS]
    cols += [f"z_{anom_col}" for anom_col, _ in ZSCORE_PAIRS]
    cols += ["aridity_proxy", "soil_moisture_depletion", "bare_soil_change"]
    return cols