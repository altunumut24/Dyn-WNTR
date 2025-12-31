"""
Interactive Mode Visualization Callbacks

Callbacks for network visualization in interactive mode.
"""

from dash import dcc, html, Input, Output, State, callback, no_update
import dash_bootstrap_components as dbc

from dashboard.state.global_state import global_state
from modules.visualization import (
    create_network_plot,
    create_pressure_colorbar,
    create_flow_colorbar,
    create_state_visualization_plot,
)


@callback(
    [Output('pressure-nodes-dropdown', 'options'),
     Output('pressure-nodes-dropdown', 'value'),
     Output('flow-links-dropdown', 'options'),
     Output('flow-links-dropdown', 'value')],
    [Input('network-loaded', 'data'),
     Input('network-metadata', 'data')],
    prevent_initial_call=True
)
def update_monitoring_options(network_loaded, metadata):
    """Update monitoring dropdown options when network is loaded."""
    if not network_loaded or not metadata:
        return [], [], [], []

    # Create options for dropdowns
    node_options = [{"label": f"{name} (Node)", "value": name} for name in metadata['node_names']]
    link_options = [{"label": f"{name} (Link)", "value": name} for name in metadata['link_names']]

    # Set initial values (first 5 elements)
    initial_nodes = metadata['node_names'][:5]
    initial_links = metadata['link_names'][:5]

    return node_options, initial_nodes, link_options, initial_links


@callback(
    [Output('pressure-nodes-dropdown', 'value', allow_duplicate=True),
     Output('flow-links-dropdown', 'value', allow_duplicate=True)],
    Input('sim-initialized', 'data'),
    [State('pressure-nodes-dropdown', 'value'),
     State('flow-links-dropdown', 'value'),
     State('network-metadata', 'data')],
    prevent_initial_call=True
)
def ensure_monitoring_on_init(sim_initialized, current_nodes, current_links, metadata):
    """Ensure monitoring elements are selected when simulation is initialized."""
    if sim_initialized and metadata:
        # If no elements are currently selected, select defaults
        if not current_nodes:
            current_nodes = metadata['node_names'][:5]
        if not current_links:
            current_links = metadata['link_names'][:5]

    return current_nodes or [], current_links or []


@callback(
    [Output('network-map-container', 'children'),
     Output('color-legends-container', 'children'),
     Output('state-map-container', 'children')],
    [Input('network-loaded', 'data'),
     Input('map-height-select', 'value'),
     Input('node-size-select', 'value'),
     Input('selected-nodes', 'data'),
     Input('selected-links', 'data'),
     Input('sim-initialized', 'data'),
     Input('simulation-data', 'data'),
     Input('show-labels-always', 'data')],
    prevent_initial_call=True
)
def update_network_maps(network_loaded, map_height, node_size,
                       selected_nodes, selected_links, sim_initialized, simulation_data, show_labels_always):
    """Update both network map visualizations."""
    try:
        if not network_loaded or global_state['env'] is None:
            return "", "", ""

        wn = global_state['env'].simulation._wn
        show_sim_data = sim_initialized or False

        # Create network plot using existing visualization module
        map_height_int = int(map_height) if map_height else 700
        node_size_float = float(node_size) if node_size else 1.0

        # Primary network plot (pressure/flow)
        fig = create_network_plot(
            wn,
            selected_nodes or [],
            selected_links or [],
            show_simulation_data=show_sim_data,
            sim_initialized=sim_initialized or False,
            height=map_height_int,
            node_size_scale=node_size_float,
            show_labels_always=show_labels_always
        )

        map_component = dcc.Graph(id="network-graph", figure=fig)

        # State visualization plot
        state_fig = create_state_visualization_plot(
            wn,
            height=map_height_int,
            node_size_scale=node_size_float,
            show_labels_always=show_labels_always
        )

        state_component = dcc.Graph(id="state-graph", figure=state_fig)

        # Create color legends if showing simulation data
        legends = ""
        if show_sim_data:
            # Get current data for legends (simplified for now)
            pressure_fig = create_pressure_colorbar(0, 100)  # Default range
            flow_fig = create_flow_colorbar(-10, 10)  # Default range

            legends = dbc.Row([
                dbc.Col([
                    dcc.Graph(figure=pressure_fig, style={"height": "120px"})
                ], width=6),
                dbc.Col([
                    dcc.Graph(figure=flow_fig, style={"height": "120px"})
                ], width=6)
            ])

        return map_component, legends, state_component

    except Exception as e:
        error_msg = f"Error updating maps: {str(e)}"
        print(error_msg)
        return dbc.Alert(error_msg, color="danger"), "", ""
