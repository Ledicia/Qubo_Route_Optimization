"""
Utilities for geospatial distance and travel-time matrix construction.

Single source of truth for:
- Haversine distance between two sets of coordinates
- Distance matrices
- Time matrices (distance -> time)
- Optional simple normalizations (if you want them here)

No file I/O should live here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Tuple, Union


EARTH_RADIUS_KM = 6371.0


def _to_latlon_array(df_or_array: Union[pd.DataFrame, np.ndarray], lat_col="LATITUD", lon_col="LONGITUD") -> np.ndarray:
    """
    Convert a DataFrame with lat/lon columns or an ndarray (N,2) into ndarray (N,2) in degrees.
    """
    if isinstance(df_or_array, pd.DataFrame):
        if lat_col not in df_or_array.columns or lon_col not in df_or_array.columns:
            raise ValueError(f"Missing columns '{lat_col}'/'{lon_col}' in DataFrame.")
        arr = df_or_array[[lat_col, lon_col]].to_numpy(dtype=float)
    else:
        arr = np.asarray(df_or_array, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError("Expected array of shape (N,2) for lat/lon.")
    return arr


def haversine_distance_matrix(
    A: Union[pd.DataFrame, np.ndarray],
    B: Union[pd.DataFrame, np.ndarray],
    *,
    lat_col="LATITUD",
    lon_col="LONGITUD",
    radius_km: float = EARTH_RADIUS_KM
) -> np.ndarray:
    """
    Compute haversine distance matrix (km) between sets A (N,2) and B (M,2).
    Returns array (N,M) in km.
    """
    a = _to_latlon_array(A, lat_col, lon_col)
    b = _to_latlon_array(B, lat_col, lon_col)

    a_rad = np.deg2rad(a)
    b_rad = np.deg2rad(b)

    lat1 = a_rad[:, 0][:, None]
    lon1 = a_rad[:, 1][:, None]
    lat2 = b_rad[:, 0][None, :]
    lon2 = b_rad[:, 1][None, :]

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    sin_dlat = np.sin(dlat / 2.0)
    sin_dlon = np.sin(dlon / 2.0)

    aa = sin_dlat**2 + np.cos(lat1) * np.cos(lat2) * sin_dlon**2
    cc = 2.0 * np.arcsin(np.sqrt(np.clip(aa, 0.0, 1.0)))

    return radius_km * cc


def distance_to_time_matrix(distance_km: np.ndarray, *, speed_kmh: float = 70.0, round_decimals: int | None = 2) -> np.ndarray:
    """
    Convert distance matrix (km) into travel time (hours) using fixed speed (km/h).
    """
    if speed_kmh <= 0:
        raise ValueError("speed_kmh must be > 0.")
    t = np.asarray(distance_km, dtype=float) / float(speed_kmh)
    if round_decimals is not None:
        t = np.round(t, round_decimals)
    return t

def normalize_data(t_ij: np.ndarray, mode: str = "max", tiny: float = 1e-12) -> np.ndarray:
    """
    Normalize data.

    Parameters
        t_ij (np.ndarray): Accepted shapes: (N, N), (N,), (N, 1), (1, N)
        mode (str, default="max"): Normalization mode:
            - "max": scale values by the maximum relevant value
            - "8h": express time relative to an 8-hour working day
        tiny (float, default=1e-12): Small value to avoid division by zero.

    Returns
        Normalized np.ndarray with the same logical structure (shape) as the input
    """
    t_ij = np.asarray(t_ij, dtype=float)

    # ---------------------------------------------------------
    # Case 1: square matrix (N, N)
    # ---------------------------------------------------------
    if t_ij.ndim == 2 and t_ij.shape[0] == t_ij.shape[1]:
        n_cities = t_ij.shape[0]

        if mode == "max":
            # Use upper triangle without diagonal to avoid self-distances
            off_diag = t_ij[np.triu_indices(n_cities, 1)]
            scale = max(np.max(off_diag) if off_diag.size > 0 else np.max(t_ij), tiny)
            return t_ij / scale

        elif mode == "8h":
            return t_ij / 8.0

        else:
            raise ValueError("mode must be 'max' or '8h'")

    # ---------------------------------------------------------
    # Case 2: vector-like input -> convert to shape (N,)
    # ---------------------------------------------------------
    if t_ij.ndim == 1:
        vec = t_ij

    elif t_ij.ndim == 2 and 1 in t_ij.shape:
        vec = t_ij.reshape(-1)

    else:
        raise ValueError(
            "Input must be either a square matrix (N,N), a vector (N,), "
            "or a row/column vector ((1,N) or (N,1))."
        )

    if mode == "max":
        scale = max(np.max(vec), tiny)
        return vec / scale

    elif mode == "8h":
        return vec / 8.0

    else:
        raise ValueError("mode must be 'max' or '8h'")


def build_distance_and_time_matrices(
    points_df: pd.DataFrame,
    tech_df: pd.DataFrame,
    *,
    speed_kmh: float = 70.0,
    lat_col="LATITUD",
    lon_col="LONGITUD",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience helper:
    - point->point distance (P,P)
    - tech->point distance (T,P)
    - point->point time (P,P)
    - tech->point time (T,P)

    Does NOT do any file I/O.
    """
    d_pp = haversine_distance_matrix(points_df, points_df, lat_col=lat_col, lon_col=lon_col)
    d_tp = haversine_distance_matrix(tech_df, tech_df.__class__(points_df), lat_col=lat_col, lon_col=lon_col)  # not safe

    # ^ above is messy; keep it explicit:
    d_tp = haversine_distance_matrix(tech_df, points_df, lat_col=lat_col, lon_col=lon_col)

    t_pp = distance_to_time_matrix(d_pp, speed_kmh=speed_kmh)
    t_tp = distance_to_time_matrix(d_tp, speed_kmh=speed_kmh)

    return d_pp, d_tp, t_pp, t_tp