"""
Dash Application Instance

This module creates and exports the shared Dash app instance.
All callback modules import from here to register their callbacks.
"""

import dash
import dash_bootstrap_components as dbc

# Initialize Dash app with Bootstrap theme
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    suppress_callback_exceptions=True
)
app.title = "Interactive Water Network Event Simulator"
