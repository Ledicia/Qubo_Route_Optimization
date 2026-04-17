"""
Input loading and preprocessing.
1. Reading the input Excel files
2. Validating required coordinate columns
3. Computing distance matrices
4. Converting distances to travel times
5. Extracting problem vectors (priority, service time, ids)

The returned objects are the fundamental inputs used later by
clustering / routing / optimization steps.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .spatial_utils import (
    haversine_distance_matrix,
    distance_to_time_matrix,
)


def load_problem_data(
    *,
    input_dir: str | Path,
    cities_file: str,
    technicians_file: str,
    speed_kmh: float,
    lat_col: str,
    lon_col: str,
    priority_col: str,
    service_time_col: str,
    city_id_col: str,
):
    """
    Load input data and construct the base matrices/vectors of the problem.

    Parameters
        input_dir: Directory containing the input Excel files.
        cities_file: Excel file containing the inspection points (cities).
        technicians_file: Excel file containing technician starting locations.
        speed_kmh: Assumed average travel speed used to convert distance → travel time.
        lat_col: Name of the latitude column in both datasets.
        lon_col: Name of the longitude column in both datasets.
        priority_col: Column in the cities file indicating priority of each inspection.
        service_time_col: Column indicating execution time required at each inspection point.
        city_id_col: Unique identifier for each inspection point.

    Returns
        dict containing:
            cities_df (pandas.DataFrame): Table containing all inspection points.
            tech_df (pandas.DataFrame): Table containing technician starting locations.
            t_ij (np.ndarray): Travel time matrix between inspection points.
                Shape (n_cities, n_cities) => Element (i,j) represents travel time from city i -> city j.
            t_tech_city (np.ndarray): Travel time from technician starting locations to inspection points.
                Shape (n_technicians, n_cities)
            priorities (np.ndarray): Priority weight of each inspection point.
                Shape (n_cities,)
            service_time (np.ndarray): Time required to perform the inspection once a technician arrives.
                Shape (n_cities,)
            city_ids (np.ndarray): Unique identifiers corresponding to rows in cities_df.
                Shape (n_cities,)
    """

    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    cities_path = input_dir / cities_file
    tech_path = input_dir / technicians_file

    if not cities_path.exists():
        raise FileNotFoundError(f"Cities file not found: {cities_path}")

    if not tech_path.exists():
        raise FileNotFoundError(f"Technicians file not found: {tech_path}")

    ## 1. Load raw data
    cities_df = pd.read_excel(cities_path)
    tech_df = pd.read_excel(tech_path)

    ## 2. Validate coordinates
    for col in [lat_col, lon_col]:

        if col not in cities_df.columns:
            raise ValueError(
                f"Cities file missing column '{col}'. Found: {list(cities_df.columns)}"
            )

        if col not in tech_df.columns:
            raise ValueError(
                f"Technicians file missing column '{col}'. Found: {list(tech_df.columns)}"
            )

    ## 3. Distance matrices
    # 3.1 distance between inspection points
    d_ij = haversine_distance_matrix(
        cities_df,
        cities_df,
        lat_col=lat_col,
        lon_col=lon_col,
    )

    # 3.2 distance from technician starting locations to inspection points
    d_tech_city = haversine_distance_matrix(
        tech_df,
        cities_df,
        lat_col=lat_col,
        lon_col=lon_col,
    )

    ## 4. Time matrices
    # 4.1 convert km → hours using assumed travel speed
    t_ij = distance_to_time_matrix(
        d_ij,
        speed_kmh=speed_kmh,
    )

    t_tech_city = distance_to_time_matrix(
        d_tech_city,
        speed_kmh=speed_kmh,
    )

    ## 5. Problem vectors
    if priority_col not in cities_df.columns:
        raise ValueError(f"Column '{priority_col}' not found in cities file")

    priorities = cities_df[priority_col].to_numpy(dtype=float)

    if service_time_col not in cities_df.columns:
        raise ValueError(f"Column '{service_time_col}' not found in cities file")

    service_time = cities_df[service_time_col].to_numpy(dtype=float)

    if city_id_col not in cities_df.columns:
        raise ValueError(f"Column '{city_id_col}' not found in cities file")

    city_ids = cities_df[city_id_col].to_numpy()

    return {
        "cities_df": cities_df,
        "tech_df": tech_df,
        "t_ij": t_ij,
        "t_tech_city": t_tech_city,
        "priorities": priorities,
        "service_time": service_time,
        "city_ids": city_ids,
    }