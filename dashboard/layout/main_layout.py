"""
Main Layout

This module contains the main application layout creation function.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc

from dashboard.state.stores import create_stores
from modules.dash_ui_components import create_event_configuration_modal


def create_layout():
    """Create the main application layout."""
    return dbc.Container([
        # Store components
        html.Div(create_stores()),

        # Toast container for notifications
        html.Div(id="toast-container", style={
            "position": "fixed",
            "top": "2rem",
            "right": "2rem",
            "zIndex": 1050
        }),

        create_event_configuration_modal(),

        # Hidden monitoring dropdowns for automatic selection
        html.Div([
            dcc.Dropdown(id="pressure-nodes-dropdown", multi=True, style={"display": "none"}),
            dcc.Dropdown(id="flow-links-dropdown", multi=True, style={"display": "none"})
        ], style={"display": "none"}),

        # Main title
        dbc.Row([
            dbc.Col([
                html.H1("Interactive Water Network Event Simulator",
                       className="text-center mb-4 text-primary")
            ])
        ]),

        # Status messages area
        html.Div(id="status-messages-area"),

        # Tab navigation
        dbc.Row([
            dbc.Col([
                dbc.Tabs([
                    dbc.Tab(label="Interactive Mode", tab_id="interactive-tab"),
                    dbc.Tab(label="Batch Simulator", tab_id="batch-tab"),
                    dbc.Tab(label="RL Demo", tab_id="rl-demo-tab")
                ], id="main-tabs", active_tab="interactive-tab", className="mb-4")
            ])
        ]),

        # Tab content
        html.Div(id="tab-content"),

        # Footer
        html.Hr(),
        html.Footer([
            html.P("Interactive Network Simulator | Built with Dash & Plotly",
                  className="text-center text-muted small")
        ]),
    ], fluid=True, className="px-4 py-3")
