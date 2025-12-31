"""
Batch Mode Visualization Callbacks

Callbacks for batch simulation visualization.
"""

from dash import dcc, html, Input, Output, State, callback, no_update
import dash_bootstrap_components as dbc

from modules.dash_ui_components import create_professional_event_history


@callback(
    Output('batch-event-history-container', 'children'),
    [Input('batch-events', 'data'),
     Input('batch-applied-events', 'data'),
     Input('batch-current-time', 'data')],
    prevent_initial_call=True
)
def update_batch_event_history(batch_events, applied_events, current_time):
    """Display event history for batch simulation."""
    if not batch_events:
        return dbc.Alert("No events loaded", color="info")
    try:
        return create_professional_event_history(batch_events or [], applied_events or [], current_time or 0)
    except Exception as e:
        return dbc.Alert(f"Error displaying event history: {str(e)}", color="danger")
