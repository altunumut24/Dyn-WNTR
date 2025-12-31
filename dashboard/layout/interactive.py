"""
Interactive Mode Layout

This module contains the layout for the interactive simulation mode.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc

from .components import create_network_file_selector

BASE_ANIMATION_INTERVAL = 1000  # milliseconds


def create_interactive_content():
    """Create the interactive mode content."""
    interactive_main_content = [
        # Map controls row
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dbc.Alert("Click on nodes (circles) or links (squares) to select and configure events",
                                color="info", className="mb-3"),
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Map Height"),
                                dbc.Select([
                                    {"label": "600px", "value": 600},
                                    {"label": "700px", "value": 700},
                                    {"label": "800px", "value": 800},
                                    {"label": "900px", "value": 900}
                                ], value=700, id="map-height-select")
                            ], width=2),
                            dbc.Col([
                                dbc.Label("Node Size"),
                                dbc.Select([
                                    {"label": "60%", "value": 0.6},
                                    {"label": "80%", "value": 0.8},
                                    {"label": "100%", "value": 1.0},
                                    {"label": "120%", "value": 1.2}
                                ], value=1.0, id="node-size-select")
                            ], width=2),
                            dbc.Col([
                                dbc.Label("Labels"),
                                dbc.ButtonGroup([
                                    dbc.Button("Always", id="labels-always-btn", color="primary", size="sm"),
                                    dbc.Button("Hover", id="labels-hover-btn", color="outline-primary", size="sm")
                                ], className="w-100")
                            ], width=2),
                            dbc.Col([
                                dbc.Label("View"),
                                dbc.ButtonGroup([
                                    dbc.Button("Dual View", id="dual-view-btn", color="success", size="sm"),
                                    dbc.Button("Single View", id="single-view-btn", color="outline-success", size="sm")
                                ], className="w-100")
                            ], width=3)
                        ])
                    ])
                ], className="mb-3")
            ], width=12)
        ]),

        # Primary Network Map (Pressure/Flow) - Always shown
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H5("Pressure & Flow Visualization", className="mb-0")),
                    dbc.CardBody([
                        html.Div(id="network-map-container"),
                        html.Div(id="color-legends-container", className="mt-2")
                    ])
                ])
            ], width=12, id="primary-map-col")
        ], className="mb-3"),

        # Monitoring controls row
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H5("RL Agent Log", className="mb-0")),
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col(
                                dbc.Button("Toggle", id="rl-log-toggle-btn", color="secondary", size="sm"),
                                width="auto"
                            ),
                            dbc.Col(
                                dbc.Button("Clear", id="rl-log-clear-btn", color="light", size="sm", className="ms-2"),
                                width="auto"
                            ),
                        ], className="mb-2"),
                        dbc.Collapse(
                            id="rl-log-collapse",
                            is_open=False,
                            children=html.Div(
                                id="rl-agent-log-view",
                                style={
                                    "maxHeight": "220px",
                                    "overflowY": "auto",
                                    "backgroundColor": "#f8f9fa",
                                    "border": "1px solid #e9ecef",
                                    "padding": "10px",
                                    "borderRadius": "4px",
                                    "fontFamily": "monospace",
                                    "fontSize": "12px",
                                    "whiteSpace": "pre-wrap"
                                }
                            )
                        )
                    ])
                ])
            ], width=12)
        ], className="mt-3"),

        # Secondary State Map (Demands/Leaks/Closures) - Shown below in dual view
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H5("Network Operational States", className="mb-0")),
                    dbc.CardBody([
                        html.Div(id="state-map-container"),
                        dbc.Alert("Shows: Active Demands | Leaks | Closed Links",
                                color="light", className="mt-2 small")
                    ])
                ])
            ], width=12, id="state-map-col")
        ], id="state-map-row"),

        # Control panel row
        dbc.Row([
            dbc.Col([
                # Simulation controls
                dbc.Card([
                    dbc.CardHeader(html.H5("Simulation Controls")),
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col([
                                html.Div(id="sim-status"),
                                # Simulation progress
                                html.Div(id="simulation-progress-display", className="mb-3")
                            ], width=8),
                            dbc.Col([
                                # Planning controls
                                dbc.Row([
                                    dbc.Col([
                                        dbc.Label("Duration (hours)"),
                                        dbc.Input(id="duration-input", type="number",
                                                value=24, min=1, max=87600, step=1)
                                    ], width=6),
                                    dbc.Col([
                                        dbc.Label("Timestep (minutes)"),
                                        dbc.Select([
                                            {"label": "15 min", "value": 15},
                                            {"label": "30 min", "value": 30},
                                            {"label": "60 min", "value": 60},
                                            {"label": "120 min", "value": 120},
                                        ], value=60, id="timestep-select")
                                    ], width=6)
                                ], className="mb-3"),

                                # Control buttons
                                dbc.ButtonGroup([
                                    dbc.Button("Initialize", id="init-btn", color="success"),
                                    dbc.Button("Step", id="step-btn", color="primary", disabled=True),
                                    dbc.Button("Play", id="play-step-btn", color="success", disabled=True),
                                    dbc.Button("Pause", id="pause-step-btn", color="warning", disabled=True),
                                    dbc.Button("Reset", id="reset-btn", color="secondary")
                                ], className="w-100")
                            ], width=4)
                        ])
                    ])
                ])
            ], width=12)
        ], className="mt-3"),

        # Results section
        html.Hr(),
        html.Div(id="simulation-results-container"),
    ]

    return [
        dbc.Row([dbc.Col([create_network_file_selector()])], className="mb-4"),
        html.Div(id="network-status-display"),
        html.Div(id="interactive-main-area-info", children=[
             dbc.Alert("Please load a network file to begin simulation", color="info")
        ]),
        html.Div(id="interactive-main-area", style={'display': 'none'}, children=interactive_main_content),
        # Interval for auto-stepping when Play is active
        dcc.Interval(id="interactive-play-interval", interval=BASE_ANIMATION_INTERVAL, n_intervals=0, disabled=True)
    ]
