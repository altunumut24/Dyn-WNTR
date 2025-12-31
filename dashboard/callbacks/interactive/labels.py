"""
Interactive Mode Label Callbacks

Callbacks for controlling label visibility in interactive mode.
"""

from dash import Input, Output, State, ctx, callback


@callback(
    [Output('show-labels-always', 'data'),
     Output('labels-always-btn', 'color'),
     Output('labels-hover-btn', 'color')],
    [Input('labels-always-btn', 'n_clicks'),
     Input('labels-hover-btn', 'n_clicks')],
    State('show-labels-always', 'data'),
    prevent_initial_call=True
)
def toggle_label_visibility(always_clicks, hover_clicks, current_state):
    """Toggle between always showing labels and showing on hover only."""
    ctx_triggered = ctx.triggered_id if hasattr(ctx, "triggered_id") else None

    if ctx_triggered == 'labels-always-btn':
        # Always on mode
        return True, "primary", "outline-primary"
    elif ctx_triggered == 'labels-hover-btn':
        # Hover only mode
        return False, "outline-primary", "primary"

    # Default state - return current with appropriate button colors
    if current_state:
        return True, "primary", "outline-primary"
    else:
        return False, "outline-primary", "primary"


@callback(
    [Output('view-mode', 'data'),
     Output('dual-view-btn', 'color'),
     Output('single-view-btn', 'color'),
     Output('state-map-row', 'style')],
    [Input('dual-view-btn', 'n_clicks'),
     Input('single-view-btn', 'n_clicks')],
    State('view-mode', 'data'),
    prevent_initial_call=True
)
def toggle_view_mode(dual_clicks, single_clicks, current_mode):
    """Toggle between dual and single view modes - vertical stacking."""
    ctx_triggered = ctx.triggered_id if hasattr(ctx, "triggered_id") else None

    if ctx_triggered == 'dual-view-btn':
        # Dual view mode - show state plot below pressure/flow plot
        return 'dual', "success", "outline-success", {}
    elif ctx_triggered == 'single-view-btn':
        # Single view mode - hide state plot, show only pressure/flow plot
        return 'single', "outline-success", "success", {"display": "none"}

    # Default state based on current mode
    if current_mode == 'dual':
        return 'dual', "success", "outline-success", {}
    else:
        return 'single', "outline-success", "success", {"display": "none"}


@callback(
    Output('rl-log-collapse', 'is_open'),
    Input('rl-log-toggle-btn', 'n_clicks'),
    State('rl-log-collapse', 'is_open'),
    prevent_initial_call=True
)
def toggle_rl_log(n, is_open):
    """Toggle the RL log collapse."""
    return not is_open if n else (is_open or False)


@callback(
    Output('rl-agent-logs', 'data', allow_duplicate=True),
    Input('rl-log-clear-btn', 'n_clicks'),
    prevent_initial_call=True
)
def clear_rl_log(n):
    """Clear the RL log."""
    import dash
    if n:
        return []
    return dash.no_update


@callback(
    Output('rl-agent-log-view', 'children'),
    Input('rl-agent-logs', 'data')
)
def render_rl_log_view(log_lines):
    """Render the RL log view."""
    from dashboard.helpers.graph_utils import render_rl_log
    return render_rl_log(log_lines)
