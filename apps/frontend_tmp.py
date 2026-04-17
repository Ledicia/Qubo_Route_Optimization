from streamlit_folium import st_folium
import streamlit as st
import pandas as pd

from frontend_app import QuantumRouteApp


if __name__ == "__main__":
    app = QuantumRouteApp(
        points_path='/content/drive/MyDrive/Colab Notebooks/Computacion_Cuantica/qubo_route_optimization/inputs/cities_inspections.xlsx',
        technicians_path='/content/drive/MyDrive/Colab Notebooks/Computacion_Cuantica/qubo_route_optimization/inputs/technicians_locations.xlsx',
        results_path='/content/drive/MyDrive/Colab Notebooks/Computacion_Cuantica/qubo_route_optimization/outputs/experiment2/routes.xlsx',
        results_sheet='execution_detail',
        number_of_days=5,
        sort_solution=True,
    )
    app.render(page_title='Quantum Route Optimization')
