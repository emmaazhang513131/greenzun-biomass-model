import pandas as pd
from . import config


def load_train() -> pd.DataFrame:
    return pd.read_parquet(config.TRAIN_PARQUET)


def load_test_features() -> pd.DataFrame:
    return pd.read_parquet(config.TEST_FEATURES_PARQUET)


def load_alagac() -> pd.DataFrame:
    return pd.read_parquet(config.ALAGAC_PARQUET)


def load_feature_dictionary() -> pd.DataFrame:
    return pd.read_csv(config.FEATURE_DICT_CSV)


def load_baselines():
    preds = pd.read_csv(config.BASELINES_PRED_CSV, dtype={"location_id": str})
    tiers = pd.read_csv(config.BASELINES_TIERS_CSV, index_col=0)
    return preds, tiers


def feature_columns(fd: pd.DataFrame) -> list[str]:
    mask = (fd["role"] == "feature") & (fd["allowed"] == "yes")
    return fd.loc[mask, "column"].tolist()