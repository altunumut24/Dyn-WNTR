"""
Batch Mode Simulation Callbacks

Callbacks for batch simulation control.
"""

from dash import dcc, html, Input, Output, State, callback, no_update, ctx
import dash_bootstrap_components as dbc


@callback(
    [Output('show-labels-always', 'data', allow_duplicate=True),
     Output('batch-labels-always-btn', 'color'),
     Output('batch-labels-hover-btn', 'color')],
    [Input('batch-labels-always-btn', 'n_clicks'),
     Input('batch-labels-hover-btn', 'n_clicks')],
    State('show-labels-always', 'data'),
    prevent_initial_call=True
)
def toggle_batch_label_visibility(always_clicks, hover_clicks, current_state):
    """Toggle between always showing labels and showing on hover only in batch mode."""
    ctx_triggered = ctx.triggered_id if hasattr(ctx, "triggered_id") else None

    if ctx_triggered == 'batch-labels-always-btn':
        # Always on mode
        return True, "primary", "outline-primary"
    elif ctx_triggered == 'batch-labels-hover-btn':
        # Hover only mode
        return False, "outline-primary", "primary"

    # Default state - return current with appropriate button colors
    if current_state:
        return True, "primary", "outline-primary"
    else:
        return False, "outline-primary", "primary"


@callback(
    [Output('batch-view-mode', 'data'),
     Output('batch-dual-view-btn', 'color'),
     Output('batch-single-view-btn', 'color'),
     Output('batch-state-map-row', 'style')],
    [Input('batch-dual-view-btn', 'n_clicks'),
     Input('batch-single-view-btn', 'n_clicks')],
    State('batch-view-mode', 'data'),
    prevent_initial_call=True
)
def toggle_batch_view_mode(dual_clicks, single_clicks, current_mode):
    """Toggle between dual and single view modes in batch mode - vertical stacking."""
    ctx_triggered = ctx.triggered_id if hasattr(ctx, "triggered_id") else None

    if ctx_triggered == 'batch-dual-view-btn':
        # Dual view mode - show state plot below pressure/flow plot
        return 'dual', "success", "outline-success", {}
    elif ctx_triggered == 'batch-single-view-btn':
        # Single view mode - hide state plot, show only pressure/flow plot
        return 'single', "outline-success", "success", {"display": "none"}

    # Default state based on current mode
    if current_mode == 'dual':
        return 'dual', "success", "outline-success", {}
    else:
        return 'single', "outline-success", "success", {"display": "none"}
