"""
Utilities to load previously exported optimization results from Excel files.

This module is intended for reading pipeline outputs back into Python
structures without re-running the full optimization process.

Included loaders:
1. load_groups_from_excel: Reads a groups Excel file and reconstructs a list/array of groups.
2. load_routes_from_excel: Reads a routes Excel file and reconstructs ordered routes grouped by day/date.

Both functions return np.ndarray(dtype=object), where each element is a
Python list of city indices.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def load_groups_from_excel(
    file_path: str | Path,
    city_id_col: str = "id_city",
    date_col: str = "date",
    city_index_base: int = 0,
    sort_groups: bool = True,
) -> np.ndarray:
    """
    Load groups from an exported groups Excel file.

    Expected structure of the Excel file (there could be more cols):
      - one column identifying the group/day/date (date)
      - one column with city ids (id_city)

    The function groups rows by `date_col` and reconstructs a list of cities for each group.

    Parameters
        file_path (str | Path): Path to the Excel file containing the groups.
        city_id_col (str, default="id_city"): Column containing the city identifier.
        date_col (str, default="date"): Column used to group rows into different groups/days.
        city_index_base (int, default=0): Desired index base in the returned groups:
                                              - 0: convert ids to zero-based indices by subtracting 1
                                              - 1: keep ids as they are
        sort_groups ( bool, default=True): If True, groups are ordered by the sorted values of `date_col`.

    Returns
        np.ndarray: Object array where each element is a list of city indices.

    Example
        - Excel file:
                date | id_city
                 1   |   4
                 1   |   7
                 2   |   3
        - Output with city_index_base=0:
                np.array([[3, 6], [2]], dtype=object)
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Groups file not found: {file_path}")

    groups_df = pd.read_excel(file_path)

    for col in [date_col, city_id_col]:
        if col not in groups_df.columns:
            raise ValueError(
                f"Column '{col}' not found in groups file. "
                f"Found: {list(groups_df.columns)}"
            )

    groups = []
    grouped = groups_df.groupby(date_col, sort=sort_groups)

    for _, df_group in grouped:
        city_ids = df_group[city_id_col].tolist()

        if city_index_base == 0:
            group = [int(city_id) - 1 for city_id in city_ids]
        elif city_index_base == 1:
            group = [int(city_id) for city_id in city_ids]
        else:
            raise ValueError(
                f"Unsupported city_index_base={city_index_base}. Use 0 or 1."
            )

        groups.append(group)

    return np.array(groups, dtype=object)


def load_routes_from_excel(
    file_path: str | Path,
    city_id_col: str = "id_city",
    date_col: str = "date",
    time_col: str = "time",
    city_index_base: int = 0,
    sort_groups: bool = True,
) -> np.ndarray:
    """
    Load ordered routes from an exported routes Excel file.

    Expected structure of the Excel file (there could be more cols):
      - one column identifying the route/day/date (date)
      - one column identifying the order inside the route (time)
      - one column with city ids (id_city)

    The function groups rows by `date_col`, sorts each group by `time_col`,
    and reconstructs the ordered route for each day.


    Parameters
        file_path (str | Path): Path to the Excel file containing the routes.
        city_id_col (str, default="id_city"): Column containing the city identifier.
        date_col (str, default="date"): Column used to separate different routes/days.
        time_col (str, default="time"): Column used to sort cities within each route.
        city_index_base (int, default=0): Desired index base in the returned routes:
                                          - 0: convert ids to zero-based indices by subtracting 1
                                          - 1: keep ids as they are
        sort_groups (bool, default=True): If True, routes are ordered by the sorted values of `date_col`.

    Returns
        np.ndarray: Object array where each element is a list of city indices in route order.

    Example
        - Excel file:
            date | time | id_city
             1   |  2   |   5
             1   |  1   |   3
             2   |  1   |   8
    
        - Output with city_index_base=0:
            np.array([[2, 4], [7]], dtype=object)
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Routes file not found: {file_path}")

    routes_df = pd.read_excel(file_path)

    for col in [date_col, time_col, city_id_col]:
        if col not in routes_df.columns:
            raise ValueError(
                f"Column '{col}' not found in routes file. "
                f"Found: {list(routes_df.columns)}"
            )

    routes = []
    grouped = routes_df.groupby(date_col, sort=sort_groups)
    for _, df_route in grouped:
        df_route = df_route.sort_values(time_col)
        city_ids = df_route[city_id_col].tolist()

        if city_index_base == 0:
            route = [int(city_id) - 1 for city_id in city_ids]
        elif city_index_base == 1:
            route = [int(city_id) for city_id in city_ids]
        else:
            raise ValueError(
                f"Unsupported city_index_base={city_index_base}. Use 0 or 1."
            )

        routes.append(route)

    return np.array(routes, dtype=object)