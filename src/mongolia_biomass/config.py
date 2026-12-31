from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_INTERIM = PROJECT_ROOT / "data" / "interim"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

TRAIN_PARQUET = DATA_RAW / "train.parquet"
TEST_FEATURES_PARQUET = DATA_RAW / "test_features.parquet"
ALAGAC_PARQUET = DATA_RAW / "alagac_2022_features.parquet"
FEATURE_DICT_CSV = DATA_RAW / "feature_dictionary.csv"
BASELINES_PRED_CSV = DATA_RAW / "baselines_dev_predictions.csv"
BASELINES_TIERS_CSV = DATA_RAW / "baselines_dev_tiers.csv"

TARGET_COL = "obs"
PLOT_ID_COL = "plot_id"
LOCATION_ID_COL = "location_id"
YEAR_COL = "year"
LON_COL = "lon"
LAT_COL = "lat"
ZONE_COL = "zone"

FOLD_COL = "fold_50km"
LOCKED_TEST_FOLD = 2  # informational: this fold never appears in train.parquet

NON_FEATURE_COLUMNS = [
    "location_id", "plot_id", "year", "lon", "lat", "zone", "soum", "bag",
    "block_50km", "fold_50km", "block_100km", "fold_100km",
    "flag_over_max", "flag_unit_suspect", "obs",
]

RANDOM_SEED = 42