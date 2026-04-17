"""
Output/export utilities.

Single source of truth for:
- exporting routes (per day / group) to Excel in the expected format
- exporting cluster assignments if needed
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def export_routes_to_xlsx(
    groups: List[List[int]] | np.ndarray,
    output_path: str | Path,
    points_df: pd.DataFrame,
    sheet_name: str = "execution_detail",
    technician_id: int = 0,
    include_groups: Optional[List[int]] = None,
    skip_first_group: bool = True,
    city_index_base: int = 0,
    city_id_col: str = "id_city",
    priority_col_in_points: str = "PRIORIDAD",
    lat_col_in_points: str = "LATITUD",
    lon_col_in_points: str = "LONGITUD",
) -> Tuple[Path, pd.DataFrame]:
    """
    Export grouped solution to Excel with the same structure as the old exporter.

    Assumptions
    - groups[g] contains city indices, not necessarily external city ids.
    - If skip_first_group=True, groups[0] is treated as "unassigned" and ignored by default.
    - city_index_base controls how city indices are converted into exported ids:
        * 0 -> exported id = city_index + 1
        * 1 -> exported id = city_index

    Parameters
        groups (list[list[int]] | np.ndarray): Clustered/grouped solution. Each group contains city indices.
        output_path (str | Path): Full output filepath.
        points_df (pd.DataFrame): Original dataframe containing at least priority and coordinates.
        sheet_name (str): Excel sheet name.
        technician_id (int): Technician identifier to write in the export.
        include_groups (list[int] | None): Group indices to export. If None, all groups are exported except group 0 when skip_first_group=True.
        skip_first_group (bool): Whether to ignore groups[0] by default.
        city_index_base (int): Base of the indices contained in groups.
            If groups contain 0-based indices, use 0.
            If they already contain 1-based ids, use 1.
        city_id_col (str): Name of the exported city-id column. Use "id_city" if you prefer that.
        priority_col_in_points (str): Column name in points_df containing priority.
        lat_col_in_points (str): Latitude column in points_df.
        lon_col_in_points (str): Longitude column in points_df.

    Returns
        output_path (Path): Final written file path.
        df (pd.DataFrame): Exported dataframe.
            Output columns: ['date', 'technician', 'time', 'id_city', 'priority', 'lat', 'long']
    """

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    required_cols = {priority_col_in_points, lat_col_in_points, lon_col_in_points}
    missing = required_cols - set(points_df.columns)
    if missing:
        raise ValueError(
            f"points_df is missing required columns: {sorted(missing)}"
        )

    # Vectors aligned with original city indices
    priorities = points_df[priority_col_in_points].to_numpy()
    lats = points_df[lat_col_in_points].to_numpy()
    longs = points_df[lon_col_in_points].to_numpy()

    if include_groups is None:
        start_idx = 1 if skip_first_group else 0
        include_groups = list(range(start_idx, len(groups)))

    rows = []

    for day_idx, g in enumerate(include_groups):
        route = groups[g]

        for t, city_index in enumerate(route):
            city_index = int(city_index)

            if city_index < 0 or city_index >= len(points_df):
                raise IndexError(
                    f"City index {city_index} is out of bounds for points_df of length {len(points_df)}"
                )

            exported_city_id = city_index + 1 if city_index_base == 0 else city_index

            rows.append(
                {
                    "date": int(day_idx),
                    "technician": int(technician_id),
                    "time": int(t),
                    city_id_col: int(exported_city_id),
                    "priority": float(priorities[city_index]),
                    "lat": float(lats[city_index]),
                    "long": float(longs[city_index]),
                }
            )

    df = pd.DataFrame(rows)

    if not df.empty:
        df = df.sort_values(["date", "technician", "time"]).reset_index(drop=True)

    with pd.ExcelWriter(output_path) as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)

    return output_path, df