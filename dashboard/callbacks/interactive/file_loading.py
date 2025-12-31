"""
Interactive Mode File Loading Callbacks

Callbacks for loading network files in interactive mode.
"""

import os
import copy
import base64
import tempfile

from dash import html, dcc, Input, Output, State, callback, no_update
import dash_bootstrap_components as dbc

from dashboard.state.global_state import global_state
from modules.simulation import load_network_model
from modules.rl.envs.wdn_env import WDNEnv


@callback(
    [Output('example-networks-div', 'style'),
     Output('upload-div', 'style')],
    Input('file-source-radio', 'value'),
    prevent_initial_call=True
)
def toggle_file_source(source):
    """Toggle between example networks and file upload."""
    if source == "example":
        return {"display": "block"}, {"display": "none"}
    else:
        return {"display": "none"}, {"display": "block"}


@callback(
    Output('upload-status', 'children'),
    Input('upload-network-file', 'filename'),
    prevent_initial_call=True
)
def show_upload_status(filename):
    """Show upload status when file is selected."""
    if filename:
        return dbc.Alert([
            html.I(className="fas fa-file-check me-2"),
            f"Selected: {filename}"
        ], color="info", className="mt-2")
    return ""


@callback(
    [Output('network-loaded', 'data'),
     Output('status-messages-area', 'children'),
     Output('network-metadata', 'data'),
     Output('pressure-monitoring-nodes', 'data'),
     Output('flow-monitoring-links', 'data')],
    Input('load-network-btn', 'n_clicks'),
    [State('file-source-radio', 'value'),
     State('example-network-select', 'value'),
     State('upload-network-file', 'contents'),
     State('upload-network-file', 'filename')],
    prevent_initial_call=True
)
def load_network_callback(n_clicks, source, example_file, upload_contents, upload_filename):
    """Load network model based on user selection."""
    if n_clicks is None or n_clicks == 0:
        return False, "", {}, [], []

    try:
        # Handle source parameter safely
        source = source or "example"
        wn = None
        file_display_name = ""

        if source == "example" and example_file:
            # Load from example file
            file_path = example_file
            wn = load_network_model(file_path)
            file_display_name = os.path.basename(file_path)

        elif source == "upload" and upload_contents and upload_filename:
            # Load from uploaded file
            try:
                # Decode the uploaded file
                content_type, content_string = upload_contents.split(',')
                decoded = base64.b64decode(content_string)

                # Save to temporary file
                with tempfile.NamedTemporaryFile(mode='w', suffix='.inp', delete=False) as tmp_file:
                    tmp_file.write(decoded.decode('utf-8'))
                    temp_path = tmp_file.name

                # Load the network model from temporary file
                wn = load_network_model(temp_path)
                file_display_name = upload_filename
                file_path = upload_filename  # Use uploaded filename, not temp path

                # Clean up temporary file
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
            except Exception as upload_error:
                error_msg = dbc.Alert(f"Error processing uploaded file: {str(upload_error)}", color="danger")
                return False, error_msg, {}, [], []
        else:
            return False, dbc.Alert("Please select a file", color="danger"), {}, [], []

        # Load the network model
        if not wn:
            return False, dbc.Alert("Failed to load network file", color="danger"), {}, [], []

        if wn:
            # Store network in global state
            wn.add_pattern('gauss_pattern', [1.0, 0.5, 2.0, 0.0, 0.0, 0.0, 0.0, 1.5, 1.0, 0.5, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0])

            global_state['wn'] = wn

            # Keep an untouched copy of the original network for reset purposes
            global_state['original_wn'] = copy.deepcopy(wn)
            global_state['network_file_path'] = file_path

            # Create simulator instance
            env = WDNEnv(base_wn=wn,
                 normalize_reward=True,
                 double_dqn=True,
                 simulation_duration=6 * 3600)  # 6 hours in seconds

            agent = env.agent
            agent.eval()

            global_state['env'] = env
            global_state['agent'] = agent
            global_state['sim'] = env.simulation
            global_state['wn'] = env.simulation._wn

            # Create metadata for storage
            metadata = {
                'file_path': file_display_name,
                'node_count': len(wn.node_name_list),
                'link_count': len(wn.link_name_list),
                'node_names': list(wn.node_name_list),
                'link_names': list(wn.link_name_list)
            }

            # Initialize monitoring with first few elements
            initial_nodes = list(wn.node_name_list)[:5]
            initial_links = list(wn.link_name_list)[:5]

            success_msg = dbc.Alert(f"Network '{file_display_name}' loaded successfully!",
                                  color="success", dismissable=True)

            return True, success_msg, metadata, initial_nodes, initial_links
        else:
            error_msg = dbc.Alert("Failed to load network file", color="danger")
            return False, error_msg, {}, [], []

    except Exception as e:
        error_msg = dbc.Alert(f"Error loading network: {str(e)}", color="danger")
        return False, error_msg, {}, [], []


@callback(
    Output('network-status-display', 'children'),
    [Input('network-loaded', 'data'),
     Input('network-metadata', 'data'),
     Input('current-element', 'data'),
     Input('scheduled-events', 'data'),
     Input('applied-events', 'data')],
    prevent_initial_call=True
)
def display_network_status(network_loaded, metadata, current_element, scheduled_events, applied_events):
    """Display network status dashboard."""
    if not network_loaded or not metadata:
        return ""

    return dbc.Card([
        dbc.CardHeader(html.H4("Network Status")),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    html.H5(str(metadata['node_count']), className="text-primary"),
                    html.P("Total Nodes", className="mb-0")
                ], width=3),
                dbc.Col([
                    html.H5(str(metadata['link_count']), className="text-primary"),
                    html.P("Total Links", className="mb-0")
                ], width=3),
                dbc.Col([
                    html.H5(current_element['name'] if current_element else "None",
                           className="text-primary"),
                    html.P("Selected Element", className="mb-0"),
                    html.Small(current_element['type'] if current_element else "",
                             className="text-muted")
                ], width=3),
                dbc.Col([
                    html.H5(str(len(scheduled_events)), className="text-primary"),
                    html.P("Scheduled Events", className="mb-0"),
                    html.Small(f"{len(applied_events)} applied", className="text-muted")
                ], width=3)
            ])
        ])
    ], className="mb-4")


@callback(
    [Output('interactive-main-area', 'style'),
     Output('interactive-main-area-info', 'style')],
    Input('network-loaded', 'data'),
    prevent_initial_call=True
)
def toggle_interactive_area(network_loaded):
    """Toggle visibility of the main interactive area."""
    if network_loaded:
        return {'display': 'block'}, {'display': 'none'}
    return {'display': 'none'}, {'display': 'block'}
