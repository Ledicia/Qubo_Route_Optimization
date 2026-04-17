from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .spatial_utils import haversine_distance_matrix

class RoutingMetrics2:
    """
    Evaluate a routing/weekly plan exported to Excel (or already loaded as DataFrames).

    This class computes:
    ------------------------
    - Distance matrix between all cities (km) using a vectorized Haversine formula
    - Distance matrix between technician depots and cities (km)
    - Time matrices by dividing distance by a constant speed (km/h)
    - A solution score:
        * total priority (sum of 'priority' column)
        * total worked hours per day (travel + service)

    Parameters
    ----------
    speed : float, optional (70 by default)
        Mean velocity (km/h) to convert distance to time.
    cities_df : pd.DataFrame, optional
        DataFrame with information regarding a city id, its coordinates, the priority of the city incidence and the service time.
        If None, it uses cities_path leading to where the file is located.
    technicians_df : pd.DataFrame, optional
        DataFrame with information regarding the distance of each technician start/end point and each city.
        If None, it uses technicians_path leading to where the file is located.
    solution_df : pd.DataFrame, optional
        DataFrame with information regarding the solution (cities visited by the technician each day in order, their coordinates and their priority)
        If None, it uses results_path leading to where the file is located.
    cities_path : str, optional
        Route to cities_df.
    technicians_path : str, optional
        Route to technicians_df.
    results_path : str, optional
        Route to solution_df.
    results_sheet : str, optional ('execution_detail' by default)
        Excel file sheet where the solution is located in the solution_df.
    sort_solution : bool, optional (True by default)
        If True, orders solution_df by day, technician and time so the solution will be deterministic.

    Column requirements
    -------------------
    - cities_df: ['IDE_INSPECCION','LATITUD','LONGITUD','T_TOTAL (HORAS)']
    - technicians_df: ['LATITUD','LONGITUD']
    - solution_df: ['date','technician','time','id_point','priority']
    """

    def __init__(
        self,
        speed: float = 70,
        cities_df: Optional[pd.DataFrame] = None,
        technicians_df: Optional[pd.DataFrame] = None,
        solution_df: Optional[pd.DataFrame] = None,
        cities_path: Optional[str] = None,
        technicians_path: Optional[str] = None,
        results_path: Optional[str] = None,
        results_sheet: str = "execution_detail",
        sort_solution: bool = True,
    ) -> None:

        self.speed = float(speed)

        # -----------------------
        # Load / use DataFrames
        # -----------------------
        if cities_df is None:
            if not cities_path:
                raise ValueError(
                    "Please, introduce a city dataframe or a path leading to this city dataframe."
                )
            cities_df = pd.read_excel(cities_path)

        if technicians_df is None:
            if not technicians_path:
                raise ValueError(
                    "Please introduce a technician dataframe or a path leading to this technician dataframe."
                )
            technicians_df = pd.read_excel(technicians_path)

        if solution_df is None:
            if not results_path:
                raise ValueError(
                    "Please introduce a solution dataframe or a path leading to this solution dataframe."
                )
            solution_df = pd.read_excel(results_path, sheet_name=results_sheet)

        # -----------------------
        # Validate required cols
        # -----------------------
        self._validate_cities_df(cities_df)
        self._validate_technicians_df(technicians_df)
        self._validate_solution_df(solution_df)

        # -----------------------
        # Normalize / clean inputs
        # -----------------------
        cities_df = cities_df.copy()
        technicians_df = technicians_df.copy()
        solution_df = solution_df.copy()

        cities_df["T_TOTAL (HORAS)"] = cities_df["T_TOTAL (HORAS)"].round(2)
        solution_df["id_point"] = solution_df["id_point"].astype(int)

        if sort_solution:
            solution_df = solution_df.sort_values(["date", "technician", "time"]).reset_index(
                drop=True
            )

        self.cities_df = cities_df
        self.technicians_df = technicians_df
        self.solution_df = solution_df

        # -----------------------
        # Pre-compute distances and times
        # -----------------------
        self.cities_distance_matrix = haversine_distance_matrix(
            cities_df["LATITUD"].to_numpy(float),
            cities_df["LONGITUD"].to_numpy(float),
            cities_df["LATITUD"].to_numpy(float),
            cities_df["LONGITUD"].to_numpy(float),
        )

        self.technicians_to_cities_distance_matrix = haversine_distance_matrix(
            technicians_df["LATITUD"].to_numpy(float),
            technicians_df["LONGITUD"].to_numpy(float),
            cities_df["LATITUD"].to_numpy(float),
            cities_df["LONGITUD"].to_numpy(float),
        )

        self.cities_time_matrix = self._distance_to_time(self.cities_distance_matrix)
        self.technicians_to_cities_time_matrix = self._distance_to_time(
            self.technicians_to_cities_distance_matrix
        )

        ids = self.cities_df["IDE_INSPECCION"].to_numpy()
        self._id_to_pos = {int(v): int(i) for i, v in enumerate(ids)}

        self._service_time_by_pos = self.cities_df["T_TOTAL (HORAS)"].to_numpy(dtype=float)

    # ==========================================================
    # Core metric
    # ==========================================================
    def evaluate_solution(self, number_of_days: int) -> Dict[str, Any]:

        sol = self.solution_df
        sol_dict: Dict[str, Any] = {"priority": float(sol["priority"].sum()), "time": []}

        by_day = {d: df for d, df in sol.groupby("date", sort=False)}

        for day in range(number_of_days):

            day_df = by_day.get(day)

            if day_df is None or day_df.empty:
                sol_dict["time"].append(0.0)
                continue

            total_time_day = 0.0

            for tech_id, tech_df in day_df.groupby("technician", sort=False):

                tech_df = tech_df.sort_values(["time"], kind="mergesort")

                ids_route = tech_df["id_point"].to_numpy(dtype=int)

                try:
                    pos = np.fromiter(
                        (self._id_to_pos[int(x)] for x in ids_route),
                        dtype=int,
                        count=len(ids_route),
                    )
                except KeyError as e:
                    raise KeyError(f"IDE_INSPECCION {e.args[0]} no existe en cities.")

                tech = int(tech_id)

                t = float(self.technicians_to_cities_time_matrix[tech, pos[0]])

                if len(pos) > 1:
                    t += float(self.cities_time_matrix[pos[:-1], pos[1:]].sum())

                t += float(self.technicians_to_cities_time_matrix[tech, pos[-1]])

                t += float(self._service_time_by_pos[pos].sum())

                total_time_day += t

            sol_dict["time"].append(round(float(total_time_day), 2))

        return sol_dict

    # ==========================================================
    # Helpers
    # ==========================================================
    def _distance_to_time(self, distance_matrix: np.ndarray) -> np.ndarray:

        time_matrix = np.asarray(distance_matrix, dtype=float) / float(self.speed)
        return np.round(time_matrix, 2)

    # ==========================================================
    # Internal validations
    # ==========================================================
    @staticmethod
    def _validate_cities_df(df: pd.DataFrame) -> None:

        required = {"IDE_INSPECCION", "LATITUD", "LONGITUD", "T_TOTAL (HORAS)"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"cities_df missing columns: {sorted(missing)}")

    @staticmethod
    def _validate_technicians_df(df: pd.DataFrame) -> None:

        required = {"LATITUD", "LONGITUD"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"technicians_df missing columns: {sorted(missing)}")

    @staticmethod
    def _validate_solution_df(df: pd.DataFrame) -> None:

        required = {"date", "technician", "time", "id_point", "priority"}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"solution_df missing columns: {sorted(missing)}")