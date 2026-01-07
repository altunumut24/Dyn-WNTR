"""
RL Demo Mode Layout

This module contains the layout for the RL demonstration mode.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc


def create_rl_demo_content():
    """Create the RL Demo mode content - continuous leak isolation demo."""
    return [
        # Configuration Card
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H4("RL Demo Configuration")),
                    dbc.CardBody([
                        dbc.Alert(
                            "This mode runs a continuous RL agent demonstration. "
                            "The agent will attempt to isolate leaks by closing pipes.",
                            color="info", className="mb-3"
                        ),
                        dbc.Row([
                            dbc.Col([
                                dbc.Label("Select Network:", className="fw-bold"),
                                dbc.Select(
                                    id='rl-demo-network-select',
                                    options=[
                                        {"label": "20x20 Branched (Default)", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/20x20_branched.inp"},
                                        {"label": "10x10 Grid", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/10x10.inp"},
                                        {"label": "10x10 Branched", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/10x10_branched.inp"},
                                        {"label": "5x5 Grid", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/5x5.inp"},
                                        {"label": "STAR6", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/STAR6.inp"},
                                        {"label": "NET_2.inp", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/NET_2.inp"},
                                        {"label": "NET_3.inp", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/NET_3.inp"},
                                        {"label": "NET_4.inp", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/NET_4.inp"},
                                        {"label": "L-TOWN Real", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/L-TOWN_Real.inp"},
                                        {"label": "CSA Base Reduced", "value": "Dyn-WNTR-GDRL-main/nodes_and_inps/CSA_Base_reduced.inp"},
                                    ],
                                    value="Dyn-WNTR-GDRL-main/nodes_and_inps/10x10_branched.inp"
                                )
                            ], width=4),
                            dbc.Col([
                                dbc.Label("Wait Steps (before leak):", className="fw-bold"),
                                dbc.Input(
                                    id='rl-demo-wait-steps-input',
                                    type='number',
                                    value=5,
                                    min=1,
                                    max=20
                                )
                            ], width=3),
                            dbc.Col([
                                dbc.Label("Max Isolation Steps:", className="fw-bold"),
                                dbc.Input(
                                    id='rl-demo-max-steps-input',
                                    type='number',
                                    value=100,
                                    min=10,
                                    max=500
                                )
                            ], width=3),
                            dbc.Col([
                                html.Br(),
                                dbc.Button(
                                    "Load Network",
                                    id='rl-demo-load-btn',
                                    color='primary',
                                    className='w-100'
                                )
                            ], width=2)
                        ])
                    ])
                ])
            ], width=12)
        ], className="mb-4"),

        # Status and Control Card
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col([
                                html.Div(id='rl-demo-status-display', children=[
                                    html.Span("Episode: ", className="fw-bold"),
                                    html.Span("0", id='rl-demo-episode-display'),
                                    html.Span(" | Step: ", className="fw-bold ms-3"),
                                    html.Span("0", id='rl-demo-step-display'),
                                    html.Span(" | Reward: ", className="fw-bold ms-3"),
                                    html.Span("0.00", id='rl-demo-reward-display'),
                                    html.Span(" | State: ", className="fw-bold ms-3"),
                                    dbc.Badge("IDLE", id='rl-demo-state-badge', color="secondary")
                                ])
                            ], width=8),
                            dbc.Col([
                                dbc.ButtonGroup([
                                    dbc.Button("Start", id='rl-demo-start-btn', color='success', disabled=True),
                                    dbc.Button("Pause", id='rl-demo-pause-btn', color='warning', disabled=True),
                                    dbc.Button("Reset", id='rl-demo-reset-btn', color='secondary', disabled=True)
                                ], className="w-100")
                            ], width=4)
                        ])
                    ])
                ])
            ], width=12)
        ], className="mb-4"),

        # Network Visualization
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H5("Network Visualization")),
                    dbc.CardBody([
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Div([
                                            html.Span("Red", style={"color": "red", "fontWeight": "bold"}),
                                            html.Span(" Leak Location", className="ms-2")
                                        ], className="mb-1"),
                                        html.Div([
                                            html.Span("Orange", style={"color": "orange", "fontWeight": "bold"}),
                                            html.Span(" Closed Pipe (Agent)", className="ms-2")
                                        ], className="mb-1"),
                                        html.Div([
                                            html.Span("Blue", style={"color": "blue", "fontWeight": "bold"}),
                                            html.Span(" Demand Node", className="ms-2")
                                        ], className="mb-1"),
                                        html.Div([
                                            html.Span("*", style={"fontWeight": "bold"}),
                                            html.Span(" Last Action", className="ms-2")
                                        ])
                                    ],
                                    style={
                                        "position": "absolute",
                                        "top": "12px",
                                        "left": "12px",
                                        "background": "rgba(255, 255, 255, 0.9)",
                                        "padding": "8px 10px",
                                        "borderRadius": "6px",
                                        "border": "1px solid #e5e7eb",
                                        "fontSize": "12px",
                                        "zIndex": 2,
                                    },
                                ),
                                html.Div(id='rl-demo-network-container', children=[
                                    dbc.Alert("Load a network to begin", color="secondary")
                                ])
                            ],
                            style={"position": "relative", "minHeight": "780px"}
                        )
                    ])
                ])
            ], width=12),
        ], className="mb-4"),

        # Agent Activity Log
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader([
                        html.H5("Agent Activity Log", className="d-inline"),
                        dbc.Button("Clear", id='rl-demo-clear-log-btn', color='outline-secondary', size='sm', className='float-end')
                    ]),
                    dbc.CardBody([
                        html.Div(
                            id='rl-demo-log-container',
                            style={
                                'maxHeight': '200px',
                                'overflowY': 'auto',
                                'fontFamily': 'monospace',
                                'fontSize': '12px',
                                'backgroundColor': '#1e1e1e',
                                'color': '#d4d4d4',
                                'padding': '10px',
                                'borderRadius': '4px'
                            },
                            children=[html.P("Waiting for demo to start...", className="text-muted")]
                        )
                    ])
                ])
            ], width=12)
        ], className="mb-4"),

        # Performance Charts
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H5("Performance Metrics", className="mb-0")),
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col([
                                html.Div([
                                    html.H6("Success Rate", className="text-center text-muted"),
                                    html.H2(id='rl-demo-success-rate', children="--", className="text-center text-success"),
                                ], className="p-2 border rounded")
                            ], width=3),
                            dbc.Col([
                                html.Div([
                                    html.H6("Avg Episode Length", className="text-center text-muted"),
                                    html.H2(id='rl-demo-avg-length', children="--", className="text-center text-info"),
                                ], className="p-2 border rounded")
                            ], width=3),
                            dbc.Col([
                                html.Div([
                                    html.H6("Total Episodes", className="text-center text-muted"),
                                    html.H2(id='rl-demo-total-episodes', children="0", className="text-center text-primary"),
                                ], className="p-2 border rounded")
                            ], width=3),
                            dbc.Col([
                                html.Div([
                                    html.H6("Avg Reward", className="text-center text-muted"),
                                    html.H2(id='rl-demo-avg-reward', children="--", className="text-center text-warning"),
                                ], className="p-2 border rounded")
                            ], width=3),
                        ], className="mb-3"),
                        dbc.Row([
                            dbc.Col([
                                dcc.Graph(id='rl-demo-performance-chart', style={'height': '250px'})
                            ], width=6),
                            dbc.Col([
                                dcc.Graph(id='rl-demo-reward-chart', style={'height': '250px'})
                            ], width=6),
                        ])
                    ])
                ])
            ], width=12)
        ])
    ]
