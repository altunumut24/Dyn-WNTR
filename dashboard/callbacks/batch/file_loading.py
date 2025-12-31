"""
Batch Mode File Loading Callbacks

Callbacks for loading event files in batch mode.
"""

import os
import base64
import tempfile
import json

from dash import dcc, html, Input, Output, State, callback, no_update
import dash_bootstrap_components as dbc


@callback(
    [Output('example-events-div', 'style'),
     Output('example-events-buttons-div', 'style'),
     Output('upload-events-div', 'style')],
    Input('event-file-source-radio', 'value'),
    prevent_initial_call=True
)
def toggle_event_file_source(src):
    """Toggle between example events and uploaded events source."""
    if src == 'example':
        return {"display": "block"}, {"display": "block"}, {"display": "none"}
    return {"display": "none"}, {"display": "none"}, {"display": "block"}


@callback(
    Output('upload-events-status', 'children'),
    Input('upload-events-file', 'filename'),
    prevent_initial_call=True
)
def show_upload_selected(filename):
    """Show selected filename after upload."""
    if filename:
        return dbc.Alert(f"Selected file: {filename}. Click 'Load Uploaded Events' to import.", color="info")
    return ""


@callback(
    [Output('batch-events', 'data', allow_duplicate=True),
     Output('batch-metadata', 'data', allow_duplicate=True),
     Output('status-messages-area', 'children', allow_duplicate=True)],
    Input('load-uploaded-events-btn', 'n_clicks'),
    [State('upload-events-file', 'contents'),
     State('upload-events-file', 'filename'),
     State('event-file-source-radio', 'value')],
    prevent_initial_call=True
)
def load_uploaded_events_btn(n_clicks, contents, filename, src_value):
    """Load uploaded events from JSON file."""
    if not n_clicks or src_value != 'upload' or contents is None or filename is None:
        return no_update, no_update, no_update
    try:
        _, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.json') as tmp:
            tmp.write(decoded)
            tmp_path = tmp.name
        with open(tmp_path, 'r') as f:
            data = json.load(f)
        if 'events' in data and 'metadata' in data:
            events = data['events']
            metadata = data['metadata']
        else:
            events = data if isinstance(data, list) else []
            metadata = {}
        if events:
            msg = dbc.Alert(f"Loaded {len(events)} events from {filename}!", color="success", dismissable=True)
            return events, metadata, msg
        else:
            msg = dbc.Alert("No events found in uploaded file", color="danger", dismissable=True)
            return [], {}, msg
    except Exception as e:
        msg = dbc.Alert(f"Error loading uploaded events: {str(e)}", color="danger", dismissable=True)
        return [], {}, msg
    finally:
        if 'tmp_path' in locals() and os.path.exists(tmp_path):
            os.unlink(tmp_path)
