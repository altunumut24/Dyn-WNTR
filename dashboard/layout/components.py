"""
Shared UI Components

This module contains shared UI components used across different modes.
"""

from dash import dcc, html
import dash_bootstrap_components as dbc

from dashboard.state.stores import create_stores


def create_network_file_selector():
    """Create network file selection interface."""
    return dbc.Card([
        dbc.CardHeader(html.H4("Network Configuration")),
        dbc.CardBody([
            dbc.Label("Network Source:", className="fw-bold"),
            dbc.RadioItems([
                {"label": "Use Example Networks", "value": "example"},
                {"label": "Upload Custom Network", "value": "upload"}
            ], value="example", id="file-source-radio", className="mb-3"),

            # Example networks dropdown
            html.Div([
                dbc.Label("Choose an example network:", className="fw-bold"),
                dbc.Select([
                    {"label": "NET_2.inp - Large Distribution Network", "value": "NET_2.inp"},
                    {"label": "NET_3.inp - Medium Distribution Network", "value": "NET_3.inp"},
                    {"label": "NET_4.inp - Sample Distribution Network", "value": "NET_4.inp"},
                    {"label": "GRID.inp - Custom Grid Network", "value": "custom_wdn.inp"},
                    {"label": "LTOWN.inp - Custom Grid Network", "value": "L-TOWN_Real.inp"},
                    {"label": "STAR6.inp - STAR6 Network", "value": "models_and_inps/STAR6.inp"},
                    {"label": "RANDOM.inp - Random Network", "value": "models_and_inps/temp_generated_network.inp"}
                ], value="NET_4.inp", id="example-network-select")
            ], id="example-networks-div"),

            # File upload
            html.Div([
                dbc.Label("Upload Network File:", className="fw-bold"),
                dcc.Upload([
                    html.Div([
                        "Drag and Drop or ",
                        html.A("Select Files", className="text-primary")
                    ], className="text-center p-4 border border-dashed rounded")
                ], id="upload-network-file", multiple=False),
                html.Div(id="upload-status")
            ], id="upload-div", style={"display": "none"}),

            # Load button
            dbc.Button("Load Network", id="load-network-btn",
                      color="primary", className="mt-3")
        ])
    ])


def create_node_selection_modal():
    """Create modal for selecting nodes to add to monitoring."""
    return dbc.Modal([
        dbc.ModalHeader("Select Nodes to Monitor"),
        dbc.ModalBody([
            html.P("Select nodes to add to pressure monitoring:"),
            dcc.Dropdown(
                id="node-selection-dropdown",
                multi=True,
                placeholder="Select nodes...",
                style={"marginBottom": "10px"}
            ),
            dbc.Alert("Selected nodes will be added to the pressure monitoring chart.",
                     color="info", className="mt-2")
        ]),
        dbc.ModalFooter([
            dbc.Button("Add Selected", id="confirm-add-nodes", color="success", className="me-2"),
            dbc.Button("Cancel", id="cancel-add-nodes", color="secondary")
        ])
    ], id="node-selection-modal", size="lg")


def create_link_selection_modal():
    """Create modal for selecting links to add to monitoring."""
    return dbc.Modal([
        dbc.ModalHeader("Select Links to Monitor"),
        dbc.ModalBody([
            html.P("Select links to add to flow monitoring:"),
            dcc.Dropdown(
                id="link-selection-dropdown",
                multi=True,
                placeholder="Select links...",
                style={"marginBottom": "10px"}
            ),
            dbc.Alert("Selected links will be added to the flow monitoring chart.",
                     color="info", className="mt-2")
        ]),
        dbc.ModalFooter([
            dbc.Button("Add Selected", id="confirm-add-links", color="success", className="me-2"),
            dbc.Button("Cancel", id="cancel-add-links", color="secondary")
        ])
    ], id="link-selection-modal", size="lg")


# Re-export create_stores for backward compatibility
__all__ = [
    'create_stores',
    'create_network_file_selector',
    'create_node_selection_modal',
    'create_link_selection_modal',
]
