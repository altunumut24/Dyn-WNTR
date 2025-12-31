"""
Batch Mode Layout

This module contains the layout for the batch simulation mode.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc

from .components import create_network_file_selector


def create_batch_content():
    """Create the simplified batch simulator content."""
    return [
        # Network file selector (reused)
        dbc.Row([dbc.Col([create_network_file_selector()])], className="mb-4"),

        # Simple batch controls
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H4("Batch Event Simulation")),
                    dbc.CardBody([
                        dbc.Alert("Load event schedule for batch simulation.", color="info", className="mb-3"),

                        # Event file source selection
                        dbc.Label("Event Source:", className="fw-bold"),
                        dbc.RadioItems([
                            {"label": "Use Example Events", "value": "example"},
                            {"label": "Upload Custom Events", "value": "upload"}
                        ], value="example", id="event-file-source-radio", className="mb-3"),

                        # Example events dropdown
                        html.Div([
                            dbc.Label("Choose example events:", className="fw-bold"),
                            dbc.Select([
                                {"label": "Generated Events 1", "value": "generated_events1.json"},
                                {"label": "Generated Events 2", "value": "generated_events2.json"}
                            ], value="generated_events1.json", id="example-events-select")
                        ], id="example-events-div"),

                        # Upload JSON
                        html.Div([
                            dbc.Label("Upload Events JSON:", className="fw-bold"),
                            dcc.Upload([
                                html.Div(["Drag and Drop or ", html.A("Select File", className="text-primary")], className="text-center p-4 border border-dashed rounded")
                            ], id="upload-events-file", multiple=False),
                            html.Div(id="upload-events-status"),
                            dbc.Button("Load Uploaded Events", id="load-uploaded-events-btn", color="success", className="mt-2", size="lg")
                        ], id="upload-events-div", style={"display": "none"}),

                        # Buttons shown only for example source
                        html.Div([
                            dbc.Button("Load Events", id="load-events-btn", color="success", size="lg"),
                            dbc.Button("Download Example Events", id="download-events-btn", color="info", className="ms-2", size="lg"),
                            dcc.Download(id="download-example-events")
                        ], id="example-events-buttons-div")
                    ])
                ])
            ], width=12)
        ], className="mb-4"),

        # Network status display (shared)
        html.Div(id="batch-network-status-display"),

        # Batch simulation area
        html.Div(id="batch-main-area")
    ]
