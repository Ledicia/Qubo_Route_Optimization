import pandas as pd
import folium
from streamlit_folium import folium_static
import streamlit as st
from typing import Optional, Sequence


ALL_COLORS: list[str] = [
    "red", "green", "purple", "orange", "darkred", "darkblue", "darkgreen",
    "cadetblue", "pink", "lightblue", "lightgreen", "gray", "black", "lightgray",
]


class QuantumRouteApp:
    """
    Streamlit + Folium app to visualize points, technicians and routes.

    Independent layers:
      - Original points (all): all points from the original dataset
      - Points by date (colors): colors points by `date` using the results file, without lines
      - Routes by date+time (lines): polylines grouped by (technician, date), ordered by `time`
      - Technicians: depot markers

    Expected columns:
      points: ["IDE_INSPECCION", "LATITUD", "LONGITUD"] (optional "PRIORIDAD")
      technicians: ["LATITUD", "LONGITUD"]
      results: ["id_city", "date", "time"] and optional "technician"
    """

    def __init__(
        self,
        points_path: Optional[str] = None,
        technicians_path: Optional[str] = None,
        results_path: Optional[str] = None,
        results_sheet: str | int | None = None,
        number_of_days: Optional[int] = None,
        sort_solution: bool = True,
        points_df: Optional[pd.DataFrame] = None,
        technicians_df: Optional[pd.DataFrame] = None,
        results_df: Optional[pd.DataFrame] = None,
        map_center: tuple[float, float] = (42.91611, -8.34366),
        zoom_start: float = 7.3,
        tiles: str = "cartodbpositron",
    ) -> None:
        self.points_path = points_path
        self.technicians_path = technicians_path
        self.results_path = results_path
        self.results_sheet = results_sheet
        self.number_of_days = number_of_days
        self.sort_solution = sort_solution

        self._points_df = points_df
        self._technicians_df = technicians_df
        self._results_df = results_df

        self.map_center = map_center
        self.zoom_start = zoom_start
        self.tiles = tiles

    # --------------------------------------------------
    # Data loading
    # --------------------------------------------------
    def _load_points(self) -> pd.DataFrame:
        if self._points_df is not None:
            return self._points_df.copy()

        if not self.points_path:
            raise ValueError("points_path or points_df is required")

        df = pd.read_excel(self.points_path)
        required = {"IDE_INSPECCION", "LATITUD", "LONGITUD"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Points file is missing required columns: {sorted(missing)}")
        return df

    def _load_technicians(self) -> pd.DataFrame:
        if self._technicians_df is not None:
            return self._technicians_df.copy()

        if not self.technicians_path:
            raise ValueError("technicians_path or technicians_df is required")

        df = pd.read_excel(self.technicians_path)
        required = {"LATITUD", "LONGITUD"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Technicians file is missing required columns: {sorted(missing)}")
        return df

    def _load_results(self) -> Optional[pd.DataFrame]:
        if self._results_df is not None:
            df = self._results_df.copy()
        elif not self.results_path:
            return None
        else:
            if self.results_sheet is None:
                df = pd.read_excel(self.results_path)
            else:
                df = pd.read_excel(self.results_path, sheet_name=self.results_sheet)

        required = {"id_city", "date", "time"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Results file is missing required columns: {sorted(missing)}")

        if "technician" not in df.columns:
            df = df.copy()
            df["technician"] = 0

        if self.sort_solution:
            df = df.sort_values(["date", "technician", "time"]).reset_index(drop=True)

        return df

    # --------------------------------------------------
    # Public render
    # --------------------------------------------------
    def render(self, page_title: str = "Quantum Route Optimization") -> None:
        st.set_page_config(page_title=page_title)
        st.title(page_title)

        points = self._load_points()
        techs = self._load_technicians()
        results = self._load_results()

        st.sidebar.header("Layers")

        show_original = st.sidebar.checkbox(
            "Original points (all)",
            value=True,
            help="Show all points from the original dataset without grouping."
        )
        show_colored_by_date = st.sidebar.checkbox(
            "Points by date (colors)",
            value=False,
            help="Color points according to `date` from the results file, without drawing lines."
        )
        draw_lines = st.sidebar.checkbox(
            "Routes by date+time (lines)",
            value=False,
            help="Draw route polylines grouped by (technician, date), ordered by `time`."
        )
        show_techs = st.sidebar.checkbox(
            "Technicians",
            value=True,
            help="Show technician depot locations."
        )

        fmap = folium.Map(
            location=self.map_center,
            zoom_start=self.zoom_start,
            tiles=self.tiles
        )

        fg_points = folium.FeatureGroup(name="Original points", show=show_original)
        fg_colored = folium.FeatureGroup(name="Points by date", show=show_colored_by_date)
        fg_routes = folium.FeatureGroup(name="Routes", show=draw_lines)
        fg_techs = folium.FeatureGroup(name="Technicians", show=show_techs)

        if show_original:
            self._plot_points(
                fmap=fmap,
                points=points,
                feature_group=fg_points,
            )

        if show_colored_by_date:
            if results is None or results.empty:
                st.warning("'Points by date' requires a results file with id_city and date columns.")
            else:
                self._plot_points_by_date(
                    fmap=fmap,
                    points=points,
                    results=results,
                    feature_group=fg_colored,
                )

        if draw_lines:
            if results is None or results.empty:
                st.warning("'Routes' requires a results file with id_city, date, time (and optionally technician).")
            else:
                self._plot_solution(
                    fmap=fmap,
                    points=points,
                    techs=techs,
                    results=results,
                    feature_group=fg_routes,
                )

        if show_techs:
            self._plot_technicians(fmap=fmap, techs=techs, feature_group=fg_techs)

        fg_points.add_to(fmap)
        fg_colored.add_to(fmap)
        fg_routes.add_to(fmap)
        fg_techs.add_to(fmap)

        folium.LayerControl(collapsed=False).add_to(fmap)
        folium_static(fmap)

    # --------------------------------------------------
    # Plot helpers
    # --------------------------------------------------
    def _plot_points(
        self,
        fmap: folium.Map,
        points: pd.DataFrame,
        feature_group: Optional[folium.FeatureGroup] = None,
    ) -> None:
        target = feature_group or fmap

        has_priority = "PRIORIDAD" in points.columns

        for _, row in points.iterrows():
            # Keep the original idea: use priority to modulate opacity if available
            if has_priority:
                opacity = max(0.1, min(1.0, 0.2 * float(row["PRIORIDAD"])))
            else:
                opacity = 1.0

            folium.CircleMarker(
                location=[row["LATITUD"], row["LONGITUD"]],
                radius=2.0,
                color="#0080bb",
                fill=True,
                fill_color="#0080bb",
                opacity=opacity,
                fill_opacity=opacity,
            ).add_to(target)

    def _plot_points_by_date(
        self,
        fmap: folium.Map,
        points: pd.DataFrame,
        results: pd.DataFrame,
        feature_group: Optional[folium.FeatureGroup] = None,
    ) -> None:
        target = feature_group or fmap

        point_lookup = points.set_index("IDE_INSPECCION")[["LATITUD", "LONGITUD"]].to_dict("index")

        used_dates = list(dict.fromkeys(results["date"].tolist()))
        date_to_color = {d: self._date_color(d, ALL_COLORS) for d in used_dates}

        drawn_ids: set[int] = set()

        for date_value, grp in results.groupby("date", dropna=False):
            color = date_to_color[date_value]

            for point_id in grp["id_city"].tolist():
                if point_id not in point_lookup:
                    continue

                lat = float(point_lookup[point_id]["LATITUD"])
                lng = float(point_lookup[point_id]["LONGITUD"])

                folium.CircleMarker(
                    location=[lat, lng],
                    radius=2.5,
                    color=color,
                    fill=True,
                    fill_color=color,
                ).add_to(target)

                drawn_ids.add(point_id)

        # Remaining points are displayed in neutral color
        remaining = set(points["IDE_INSPECCION"].tolist()) - drawn_ids
        for point_id in remaining:
            row = points.loc[points["IDE_INSPECCION"] == point_id].iloc[0]
            folium.CircleMarker(
                location=[row["LATITUD"], row["LONGITUD"]],
                radius=1.8,
                color="#0080bb",
                fill=True,
                fill_color="#0080bb",
            ).add_to(target)

    def _plot_technicians(
        self,
        fmap: folium.Map,
        techs: pd.DataFrame,
        feature_group: Optional[folium.FeatureGroup] = None,
    ) -> None:
        target = feature_group or fmap

        for idx, row in techs.reset_index(drop=True).iterrows():
            folium.Marker(
                location=[row["LATITUD"], row["LONGITUD"]],
                popup=f"Technician {idx}",
                icon=folium.Icon(color="blue", icon="wrench", prefix="fa"),
            ).add_to(target)

    def _date_color(self, date_value: int | float | str, palette: Sequence[str]) -> str:
        try:
            idx = int(date_value)
        except Exception:
            idx = abs(hash(str(date_value)))
        return palette[idx % len(palette)]

    def _plot_solution(
        self,
        fmap: folium.Map,
        points: pd.DataFrame,
        techs: pd.DataFrame,
        results: pd.DataFrame,
        feature_group: Optional[folium.FeatureGroup] = None,
    ) -> None:
        target = feature_group or fmap

        point_lookup = points.set_index("IDE_INSPECCION")[["LATITUD", "LONGITUD"]].to_dict("index")

        used_dates = list(dict.fromkeys(results["date"].tolist()))
        date_to_color = {d: self._date_color(d, ALL_COLORS) for d in used_dates}

        drawn_ids: set[int] = set()

        grouped = results.groupby(["technician", "date"], dropna=False)

        for (tech_id, date_value), grp in grouped:
            grp = grp.sort_values("time").reset_index(drop=True)
            color = date_to_color[date_value]

            # Get depot position for current technician
            try:
                depot = [
                    float(techs.loc[tech_id, "LATITUD"]),
                    float(techs.loc[tech_id, "LONGITUD"]),
                ]
            except Exception:
                # Fallback if technician index is not aligned
                depot = [
                    float(techs.iloc[0]["LATITUD"]),
                    float(techs.iloc[0]["LONGITUD"]),
                ]

            coords: list[list[float]] = [depot]
            route_ids: list[int] = []

            for point_id in grp["id_city"].tolist():
                if point_id not in point_lookup:
                    continue

                lat = float(point_lookup[point_id]["LATITUD"])
                lng = float(point_lookup[point_id]["LONGITUD"])
                coords.append([lat, lng])
                route_ids.append(point_id)

            coords.append(depot)

            # Draw route line
            if len(coords) >= 2:
                folium.PolyLine(
                    coords,
                    color=color,
                    weight=3,
                    opacity=0.85,
                ).add_to(target)

            # Draw route points
            for point_id in route_ids:
                lat = float(point_lookup[point_id]["LATITUD"])
                lng = float(point_lookup[point_id]["LONGITUD"])

                folium.CircleMarker(
                    location=[lat, lng],
                    radius=2.5,
                    color=color,
                    fill=True,
                    fill_color=color,
                ).add_to(target)

                drawn_ids.add(point_id)

        # Draw points not used in any route in a neutral color
        remaining = set(points["IDE_INSPECCION"].tolist()) - drawn_ids
        for point_id in remaining:
            row = points.loc[points["IDE_INSPECCION"] == point_id].iloc[0]
            folium.CircleMarker(
                location=[row["LATITUD"], row["LONGITUD"]],
                radius=1.8,
                color="#0080bb",
                fill=True,
                fill_color="#0080bb",
            ).add_to(target)