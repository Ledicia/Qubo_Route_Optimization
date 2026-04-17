import pandas as pd
import numpy as np
import yaml

from .spatial_utils import haversine_distance_matrix, distance_to_time_matrix

class RoutingMetrics:
    """
    Class to evaluate a solution given the following parameters.

    Parameters:
      speed : float, opcional (70 by default)
          Mean velocity (km/h) to convert distance to time.
      cities_df : pd.DataFrame, optional
          DataFrame with information regarding a city id, its coordinates, the priority of the city incidence and the service time.
          If None, it uses cities_path leading to where the file is located.
      technicians_df : pd.DataFrame, optional
          DataFrame with information regarding the distance of each technician start/end point and each city.
          If None, it uses technicians_path leading to where the file is located.
      solution_df : pd.DataFrame, optional
          DataFrame with information regarding the solution (which cities the technician visits each day and in which order together with their coordinates and their priority).
          If None, it uses solution_path leading to where the file is located.
      cities_path : str, opcional
          Route to cities_df.
      technicians_path : str, opcional
          Route to technicians_df.
      results_path : str, opcional
          Route to solution_df.
      results_sheet : str, opcional ('execution_detail' by default)
          Excel file sheet where the solution is located in the solution_df.
      sort_solution : bool, opcional (True by default)
          If True, orders solution_df by day, technician and orderinside this day for this technician so the solution will be deterministic.

    Column requirements:
    ----------------------
    - cities_df: ['IDE_INSPECCION','LATITUD','LONGITUD','T_TOTAL (HORAS)']
    - technician_df: ['LATITUD','LONGITUD']
    - solution_df: ['date','technician','time','id_city','priority']
    """

    def __init__(self,
                 speed: float = 70,
                 cities_df: pd.DataFrame = None,
                 technicians_df: pd.DataFrame = None,
                 solution_df: pd.DataFrame = None,
                 cities_path: str = None,
                 technicians_path: str = None,
                 results_path: str = None,
                 results_sheet: str = 'execution_detail',
                 sort_solution: bool = True):

        self.speed = speed

        if cities_df is None:
            if not cities_path:
                raise ValueError("Please, introduce a city dataframe or a path leading to this city dataframe.")
            cities_df = pd.read_excel(cities_path)

        if technicians_df is None:
            if not technicians_path:
                raise ValueError("Please introduce a technician dataframe or a path leading to this technician dataframe.")
            technicians_df = pd.read_excel(technicians_path)

        if solution_df is None:
            if not results_path:
                raise ValueError("Please introduce a solution dataframe or a path leading to this solution dataframe.")
            solution_df = pd.read_excel(results_path, sheet_name=results_sheet)

        cities_df['T_TOTAL (HORAS)'] = cities_df['T_TOTAL (HORAS)'].round(2)
        solution_df['id_city'] = solution_df['id_city'].astype(int)

        if sort_solution:
            solution_df = solution_df.sort_values(['date', 'technician', 'time']).reset_index(drop=True)

        self.cities_df = cities_df
        self.technicians_df = technicians_df
        self.solution_df = solution_df

        self.cities_distance_matrix = self.compute_distance(self.cities_df, self.cities_df)
        self.technicians_to_cities_distance_matrix = self.compute_distance(self.technicians_df, self.cities_df)

        self.cities_time_matrix = self.compute_time(self.cities_distance_matrix)
        self.technicians_to_cities_time_matrix = self.compute_time(self.technicians_to_cities_distance_matrix)

        self._cities_by_id = self.cities_df.set_index('IDE_INSPECCION')

        self._id_to_pos = None

    def compute_distance(self, dataframe1: pd.DataFrame, dataframe2: pd.DataFrame):
        coords1 = np.deg2rad(dataframe1[['LATITUD', 'LONGITUD']].values)
        coords2 = np.deg2rad(dataframe2[['LATITUD', 'LONGITUD']].values)

        lat1 = coords1[:, 0][:, None]
        lon1 = coords1[:, 1][:, None]
        lat2 = coords2[:, 0][None, :]
        lon2 = coords2[:, 1][None, :]

        dlat = lat1 - lat2
        dlon = lon1 - lon2
        a = np.sin(dlat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon * 0.5) ** 2
        AVG_EARTH_RADIUS = 6373.0
        return 2 * AVG_EARTH_RADIUS * np.arcsin(np.sqrt(a))

    def compute_distance_v2(self, dataframe1: pd.DataFrame, dataframe2: pd.DataFrame):

        if haversine_distance_matrix is not None:
            return haversine_distance_matrix(dataframe1, dataframe2, lat_col="LATITUD", lon_col="LONGITUD", radius_km=6373.0)

        return self.compute_distance(dataframe1, dataframe2)

    def compute_time(self, distance_matrix):

        time_matrix = distance_matrix / float(self.speed)
        return np.round(time_matrix, 2)

    def compute_time_v2(self, distance_matrix):

        if distance_to_time_matrix is not None:
            return distance_to_time_matrix(distance_matrix, speed_kmh=float(self.speed), round_decimals=2)

        return self.compute_time(distance_matrix)

    def evaluate_solution(self, number_of_days: int):

        sol_dict = {'priority': float(self.solution_df['priority'].sum()), 'time': []}

        for day in range(number_of_days):

            day_df = self.solution_df[self.solution_df['date'] == day].copy()

            if day_df.empty:
                sol_dict['time'].append(0.0)
                continue

            total_time_day = 0.0

            for tech_id, tech_df in day_df.groupby('technician', sort=False):

                tech_df = tech_df.sort_values(['time']).reset_index(drop=True)

                first_point_id = int(tech_df.iloc[0]['id_city'])
                p_idx_first = self._city_index(first_point_id)

                total_time_day += float(self.technicians_to_cities_time_matrix[int(tech_id), p_idx_first])
                total_time_day += self._service_time(first_point_id)

                for i in range(1, len(tech_df)):

                    prev_id = int(tech_df.iloc[i - 1]['id_city'])
                    curr_id = int(tech_df.iloc[i]['id_city'])

                    total_time_day += float(self._inter_city_time(prev_id, curr_id))
                    total_time_day += self._service_time(curr_id)

                last_point_id = int(tech_df.iloc[-1]['id_city'])
                p_idx_last = self._city_index(last_point_id)

                total_time_day += float(self.technicians_to_cities_time_matrix[int(tech_id), p_idx_last])

            sol_dict['time'].append(round(total_time_day, 2))

        return sol_dict

    def _city_index(self, ide_inspeccion: int) -> int:

        pos = self.cities_df.index[self.cities_df['IDE_INSPECCION'] == ide_inspeccion]

        if len(pos) == 0:
            raise KeyError(f"IDE_INSPECCION {ide_inspeccion} no existe en cities.")

        return int(pos[0])

    def _service_time(self, ide_inspeccion: int) -> float:

        try:
            return float(self._cities_by_id.loc[ide_inspeccion, 'T_TOTAL (HORAS)'])
        except KeyError:
            raise KeyError(f"IDE_INSPECCION {ide_inspeccion} no existe en cities.")

    def _inter_city_time(self, id_prev: int, id_curr: int) -> float:

        i = self._city_index(id_prev)
        j = self._city_index(id_curr)

        return float(self.cities_time_matrix[i, j])