import numpy as np
from scipy.spatial import cKDTree

from . import config

KM_PER_DEGREE_LAT = 111.0


def _project_to_km(lon, lat, ref_lat):
    x = lon * KM_PER_DEGREE_LAT * np.cos(np.radians(ref_lat))
    y = lat * KM_PER_DEGREE_LAT
    return np.column_stack([x, y])


def fit_predict_nearest_other_years(train_rows, target_rows, k=1, weighted=True):
    """k=1 reproduces Greenzun's own `nearest_other_years` baseline exactly
    (validated earlier). k>1 averages the k nearest plots' historical means
    instead of just the single nearest one -- weighted=True uses inverse-
    distance weighting (closer plots count more) rather than a plain average,
    since a plain average would treat a far-away k-th neighbor as equally
    informative as the nearest one, which isn't a reasonable assumption once
    spatial autocorrelation decays with distance."""
    plot_means = (
        train_rows.groupby(config.LOCATION_ID_COL)
        .agg(lon=(config.LON_COL, "first"), lat=(config.LAT_COL, "first"),
             obs=(config.TARGET_COL, "mean"))
        .reset_index()
    )

    ref_lat = plot_means["lat"].mean()
    train_xy = _project_to_km(plot_means["lon"].to_numpy(), plot_means["lat"].to_numpy(), ref_lat)
    target_xy = _project_to_km(
        target_rows[config.LON_COL].to_numpy(), target_rows[config.LAT_COL].to_numpy(), ref_lat
    )

    tree = cKDTree(train_xy)
    k_eff = min(k, len(plot_means))
    dist, idx = tree.query(target_xy, k=k_eff)

    obs_vals = plot_means["obs"].to_numpy()

    if k_eff == 1:
        pred = obs_vals[idx]
    else:
        neighbor_obs = obs_vals[idx]  # shape (n_target, k_eff)
        if weighted:
            w = 1.0 / np.maximum(dist, 1e-6)
            w = w / w.sum(axis=1, keepdims=True)
            pred = np.sum(neighbor_obs * w, axis=1)
        else:
            pred = neighbor_obs.mean(axis=1)

    return np.maximum(pred, 0)