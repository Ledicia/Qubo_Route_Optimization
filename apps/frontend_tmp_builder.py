from __future__ import annotations

from pathlib import Path
import textwrap


def write_frontend_tmp(
    *,
    output_file: str | Path,
    cities_path: str,
    technicians_path: str,
    results_path: str,
    results_sheet: str,
    number_of_days: int,
    sort_solution: bool = True,
    page_title: str = "Quantum Route Optimization",
) -> Path:
    """
    Create a temporary frontend entrypoint file that launches QuantumRouteApp.

    Parameters
        output_file (str | Path): Path where the temporary python file will be written.
        cities_path (str): Path to the cities Excel file.
        technicians_path (str): Path to the technicians Excel file.
        results_path (str): Path to the clustering/routing results Excel file.
        results_sheet (str): Sheet name containing the exported solution.
        number_of_days (int): Number of days/groups shown in the frontend.
        sort_solution (bool): Whether the frontend should sort the loaded solution. Default True
        page_title (str): Page title used by the Streamlit app. Default="Quantum Route Optimization"

    Returns
        Path to the written temporary file.
    """
    output_file = Path(output_file)

    app_code = textwrap.dedent(
        f"""
        from streamlit_folium import st_folium
        import streamlit as st
        import pandas as pd

        from frontend_app import QuantumRouteApp


        if __name__ == "__main__":
            app = QuantumRouteApp(
                points_path={cities_path!r},
                technicians_path={technicians_path!r},
                results_path={results_path!r},
                results_sheet={results_sheet!r},
                number_of_days={number_of_days},
                sort_solution={sort_solution},
            )
            app.render(page_title={page_title!r})
        """
    ).strip() + "\n"

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(app_code, encoding="utf-8")

    return output_file