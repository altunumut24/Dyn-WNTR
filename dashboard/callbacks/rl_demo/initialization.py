"""
RL Demo Initialization Callbacks

Callbacks for loading network and initializing RL demo mode.
"""

import os
import sys
import datetime

from dash import dcc, html, Input, Output, State, callback, no_update, ctx
import dash_bootstrap_components as dbc

from dashboard.state.global_state import global_state

# Import RL environment from Dyn-WNTR-GDRL-main
wntr_rl_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), 'Dyn-WNTR-GDRL-main')
if wntr_rl_path not in sys.path:
    sys.path.insert(0, wntr_rl_path)
from s2v_wdn_dqn.envs.wdn_env import WDNEnv as WDNEnvRL


@callback(
    [Output('rl-demo-network-loaded', 'data'),
     Output('rl-demo-start-btn', 'disabled'),
     Output('rl-demo-reset-btn', 'disabled'),
     Output('rl-demo-network-container', 'children', allow_duplicate=True),
     Output('rl-demo-logs', 'data', allow_duplicate=True)],
    Input('rl-demo-load-btn', 'n_clicks'),
    State('rl-demo-network-select', 'value'),
    prevent_initial_call=True
)
def rl_demo_load_network(n_clicks, network_path):
    """Load network for RL Demo mode using Dyn-WNTR-GDRL-main environment."""
    from .visualization import create_rl_demo_visualization

    if not n_clicks:
        return no_update, no_update, no_update, no_update, no_update

    try:
        # Create environment using Dyn-WNTR-GDRL-main
        env = WDNEnvRL(
            simulation_file_path=network_path,
            normalize_reward=True,
            double_dqn=True,
            simulation_duration=6 * 3600  # 6 hours
        )

        # Store in global state
        global_state['rl_demo_env'] = env
        global_state['rl_demo_agent'] = env.agent

        # Get network info for display
        wn = env.simulation._wn
        num_nodes = len(list(wn.node_name_list))
        num_links = len(list(wn.link_name_list))

        # Store counts for metrics calculation
        global_state['rl_demo_num_nodes'] = num_nodes
        global_state['rl_demo_num_links'] = num_links

        # Create initial network visualization
        fig = create_rl_demo_visualization(wn, [], [], [], None)

        timestamp = datetime.datetime.now().strftime('%H:%M:%S')
        logs = [f"[{timestamp}] Network loaded: {network_path}",
                f"[{timestamp}] Nodes: {num_nodes}, Links: {num_links}",
                f"[{timestamp}] Ready to start demo. Click 'Start' to begin."]

        return True, False, False, dcc.Graph(
            figure=fig,
            id='rl-demo-network-graph',
            config={"responsive": True, "scrollZoom": True, "displayModeBar": True},
            style={"height": "750px", "width": "100%"}
        ), logs

    except Exception as e:
        error_msg = f"Error loading network: {str(e)}"
        import traceback
        traceback.print_exc()
        return False, True, True, dbc.Alert(error_msg, color="danger"), [error_msg]


@callback(
    [Output('rl-demo-running', 'data'),
     Output('rl-demo-interval', 'disabled'),
     Output('rl-demo-state', 'data', allow_duplicate=True),
     Output('rl-demo-start-btn', 'disabled', allow_duplicate=True),
     Output('rl-demo-pause-btn', 'disabled'),
     Output('rl-demo-logs', 'data', allow_duplicate=True)],
    [Input('rl-demo-start-btn', 'n_clicks'),
     Input('rl-demo-pause-btn', 'n_clicks'),
     Input('rl-demo-reset-btn', 'n_clicks')],
    [State('rl-demo-running', 'data'),
     State('rl-demo-state', 'data'),
     State('rl-demo-logs', 'data'),
     State('rl-demo-network-loaded', 'data')],
    prevent_initial_call=True
)
def rl_demo_control(start_clicks, pause_clicks, reset_clicks, running, state, logs, network_loaded):
    """Handle Start/Pause/Reset buttons for RL Demo."""
    triggered_id = ctx.triggered_id
    timestamp = datetime.datetime.now().strftime('%H:%M:%S')

    if not network_loaded:
        return no_update, no_update, no_update, no_update, no_update, no_update

    if triggered_id == 'rl-demo-start-btn':
        new_logs = (logs or []) + [f"[{timestamp}] Demo STARTED - Beginning episode loop"]
        return True, False, 'RESET', True, False, new_logs

    elif triggered_id == 'rl-demo-pause-btn':
        new_logs = (logs or []) + [f"[{timestamp}] Demo PAUSED"]
        return False, True, state, False, True, new_logs

    elif triggered_id == 'rl-demo-reset-btn':
        new_logs = [f"[{timestamp}] Demo RESET - Ready to start"]
        # Reset environment
        if global_state['rl_demo_env'] is not None:
            try:
                global_state['rl_demo_env'].reset()
            except:
                pass
        return False, True, 'IDLE', False, True, new_logs

    return no_update, no_update, no_update, no_update, no_update, no_update


@callback(
    Output('rl-demo-log-container', 'children'),
    Input('rl-demo-logs', 'data'),
    prevent_initial_call=True
)
def update_rl_demo_log_display(logs):
    """Update the log display."""
    if not logs:
        return html.P("Waiting for demo to start...", className="text-muted")

    log_elements = []
    for log in logs[-50:]:  # Show last 50 logs
        # Color code based on content
        if 'ERROR' in log or 'FAILED' in log:
            color = '#ff6b6b'
        elif 'SUCCESS' in log or 'ISOLATED' in log:
            color = '#51cf66'
        elif 'ACTION' in log:
            color = '#ffd43b'
        elif 'LEAK' in log:
            color = '#ff8787'
        else:
            color = '#d4d4d4'
        log_elements.append(html.Div(log, style={'color': color, 'marginBottom': '2px'}))

    return log_elements


@callback(
    Output('rl-demo-logs', 'data', allow_duplicate=True),
    Input('rl-demo-clear-log-btn', 'n_clicks'),
    prevent_initial_call=True
)
def clear_rl_demo_logs(n_clicks):
    """Clear the log display."""
    if n_clicks:
        return []
    return no_update
