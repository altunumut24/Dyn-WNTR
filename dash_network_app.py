"""
Interactive Water Network Event Simulator - Dash Application

Modular architecture with components organized in dashboard/ package:
    dashboard/layout/      - UI layouts for each mode
    dashboard/callbacks/   - Dash callbacks organized by mode
    dashboard/state/       - State management (stores, global_state)
    dashboard/helpers/     - Utility functions
"""

import os
import sys
import re
import time
import math
import copy
import json
import base64
import tempfile
import datetime

import dash
from dash import dcc, html, Input, Output, State, ALL, MATCH, ctx, no_update
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import numpy as np
import torch

# Import app instance
from app_instance import app

# Import layout components
from dashboard.layout import (
    create_layout,
    create_interactive_content,
    create_batch_content,
    create_rl_demo_content,
)
from dashboard.layout.components import create_network_file_selector
from dashboard.state.global_state import global_state
from dashboard.state.stores import create_stores
from dashboard.helpers.graph_utils import create_simple_monitoring_chart, render_rl_log

# Import simulation modules
from modules.config import INP_FILE
from modules.dash_ui_components import (
    create_event_configuration_modal,
    create_element_properties_display,
    create_event_configuration_form,
    create_professional_event_history,
)
from modules.simulation import (
    load_network_model,
    apply_event_to_simulator,
    run_simulation_step,
    collect_simulation_data,
    initialize_simulation_data,
    reset_simulation_state,
    create_event,
    get_current_element_values,
)
from modules.visualization import (
    create_network_plot,
    create_pressure_colorbar,
    create_flow_colorbar,
    create_state_visualization_plot,
)
from modules.rl.envs.wdn_env import WDNEnv
from wntr.network.elements import LinkStatus

# ============================================
# REGISTER MODULAR CALLBACKS
# ============================================

# Interactive mode callbacks
from dashboard.callbacks.interactive import labels, file_loading, visualization

# Batch mode callbacks
from dashboard.callbacks.batch import file_loading as batch_file_loading
from dashboard.callbacks.batch import simulation as batch_simulation
from dashboard.callbacks.batch import visualization as batch_visualization

# RL Demo callbacks (fully modular)
from dashboard.callbacks.rl_demo import initialization, episode_runner

# ============================================
# SET APP LAYOUT
# ============================================

app.layout = create_layout()

# ============================================
# TAB SWITCHING CALLBACK
# ============================================

@app.callback(
    Output('tab-content', 'children'),
    Input('main-tabs', 'active_tab')
)
def render_tab_content(active_tab):
    """Render content based on selected tab."""
    if active_tab == "interactive-tab":
        return create_interactive_content()
    elif active_tab == "batch-tab":
        return create_batch_content()
    elif active_tab == "rl-demo-tab":
        return create_rl_demo_content()
    return "Select a tab"


# ============================================
# RL DEMO PERFORMANCE METRICS CALLBACK
# ============================================

@app.callback(
    [Output('rl-demo-success-rate', 'children'),
     Output('rl-demo-avg-length', 'children'),
     Output('rl-demo-total-episodes', 'children'),
     Output('rl-demo-avg-reward', 'children'),
     Output('rl-demo-performance-chart', 'figure'),
     Output('rl-demo-reward-chart', 'figure')],
    [Input('rl-demo-logs', 'data')],
    prevent_initial_call=True
)
def update_performance_metrics(logs):
    """Update performance metrics and charts by parsing logs for episode data."""
    if not logs:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="Waiting for episodes...",
            height=280,
            margin=dict(l=40, r=20, t=70, b=40)
        )
        return "--", "--", "0", "--", empty_fig, empty_fig

    # Parse logs to extract episode data
    history = []
    for log in logs:
        if 'SUCCESS:' in log or 'FAILED:' in log:
            success = 'SUCCESS:' in log
            reward_match = re.search(r'Total reward: ([-\d.]+)', log)
            reward = float(reward_match.group(1)) if reward_match else 0.0
            steps_match = re.search(r'in (\d+) steps|steps \((\d+)\)', log)
            if steps_match:
                steps = int(steps_match.group(1) or steps_match.group(2))
            else:
                steps = 100
            history.append({
                'episode': len(history) + 1,
                'steps': steps,
                'reward': reward,
                'success': success
            })

    if not history:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="Waiting for episodes...", height=280, margin=dict(l=40, r=20, t=70, b=40))
        return "--", "--", "0", "--", empty_fig, empty_fig

    # Calculate metrics
    total_episodes = len(history)
    successes = sum(1 for h in history if h.get('success'))
    success_rate = (successes / total_episodes * 100) if total_episodes > 0 else 0
    avg_length = sum(h.get('steps', 0) for h in history) / total_episodes if total_episodes > 0 else 0
    avg_reward = sum(h.get('reward', 0) for h in history) / total_episodes if total_episodes > 0 else 0

    # Create success/failure chart
    episodes = [h.get('episode', i+1) for i, h in enumerate(history)]
    success_cumulative = []
    running_successes = 0
    for i, h in enumerate(history):
        if h.get('success'):
            running_successes += 1
        success_cumulative.append(running_successes / (i + 1) * 100)

    perf_fig = go.Figure()
    perf_fig.add_trace(go.Scatter(
        x=episodes, y=success_cumulative,
        mode='lines+markers', name='Success Rate %',
        line=dict(color='#28a745', width=2), marker=dict(size=6)
    ))
    perf_fig.add_trace(go.Bar(
        x=episodes, y=[h.get('steps', 0) for h in history],
        name='Episode Length',
        marker_color=['#28a745' if h.get('success') else '#dc3545' for h in history],
        opacity=0.6, yaxis='y2'
    ))
    perf_fig.update_layout(
        title=dict(text="Success Rate & Episode Length", y=0.95, x=0.5, xanchor='center'),
        xaxis_title="Episode",
        yaxis=dict(title="Success Rate %", side='left', range=[0, 105]),
        yaxis2=dict(title="Steps", side='right', overlaying='y', range=[0, max(h.get('steps', 1) for h in history) * 1.2]),
        height=280, margin=dict(l=50, r=50, t=70, b=40),
        legend=dict(orientation='h', yanchor='bottom', y=1.08, x=0.5, xanchor='center'),
        hovermode='x unified'
    )

    # Create reward chart
    rewards = [h.get('reward', 0) for h in history]
    reward_fig = go.Figure()
    reward_fig.add_trace(go.Scatter(
        x=episodes, y=rewards, mode='lines+markers', name='Episode Reward',
        line=dict(color='#ffc107', width=2),
        marker=dict(size=8, color=['#28a745' if h.get('success') else '#dc3545' for h in history])
    ))
    if len(rewards) >= 3:
        rolling_avg = []
        for i in range(len(rewards)):
            start_idx = max(0, i - 4)
            rolling_avg.append(sum(rewards[start_idx:i+1]) / (i - start_idx + 1))
        reward_fig.add_trace(go.Scatter(
            x=episodes, y=rolling_avg, mode='lines', name='Rolling Avg (5)',
            line=dict(color='#17a2b8', width=2, dash='dash')
        ))
    reward_fig.update_layout(
        title=dict(text="Reward per Episode", y=0.95, x=0.5, xanchor='center'),
        xaxis_title="Episode", yaxis_title="Total Reward",
        height=280, margin=dict(l=50, r=20, t=70, b=40),
        legend=dict(orientation='h', yanchor='bottom', y=1.08, x=0.5, xanchor='center'),
        hovermode='x unified'
    )

    return f"{success_rate:.1f}%", f"{avg_length:.1f}", str(total_episodes), f"{avg_reward:.1f}", perf_fig, reward_fig


# ============================================
# INTERACTIVE MODE - SIMULATION CALLBACKS
# ============================================

BASE_ANIMATION_INTERVAL = 1000

@app.callback(
    [Output('sim-initialized', 'data'),
     Output('sim-status', 'children'),
     Output('simulation-duration-hours', 'data'),
     Output('simulation-timestep-minutes', 'data')],
    Input('init-btn', 'n_clicks'),
    [State('duration-input', 'value'),
     State('timestep-select', 'value'),
     State('network-loaded', 'data'),
     State('sim-initialized', 'data')],
    prevent_initial_call=True
)
def handle_simulation_initialize(n_clicks, duration_hours, timestep_minutes, network_loaded, current_status):
    """Handle simulation initialize button."""
    if not n_clicks or not network_loaded or global_state.get('env') is None:
        return current_status or False, dbc.Alert("No network loaded", color="warning"), 24, 60

    try:
        duration_hours = int(duration_hours or 24)
        timestep_minutes = int(timestep_minutes or 60)

        if duration_hours > 87600:
            return False, dbc.Alert("Duration too large (max 10 years)", color="warning"), 24, 60

        duration_seconds = duration_hours * 3600
        timestep_seconds = timestep_minutes * 60

        global_state['duration_seconds'] = duration_seconds
        global_state['timestep_seconds'] = timestep_seconds

        env = global_state['env']
        state, edge_feats, edge_status = env.reset(global_timestep=timestep_seconds, duration=duration_seconds)

        global_state['rl_state'] = state
        global_state['rl_edge_feats'] = edge_feats
        global_state['rl_edge_status'] = edge_status

        agent = env.agent
        agent.reset_episode()

        global_state['wn'] = env.simulation._wn
        global_state['agent'] = agent
        global_state['total_reward'] = 0
        global_state['sim_initialized'] = True

        return True, dbc.Alert("Simulation Initialized!", color="success"), duration_hours, timestep_minutes

    except Exception as e:
        return False, dbc.Alert(f"Initialization Error: {str(e)}", color="danger"), 24, 60


@app.callback(
    [Output('sim-initialized', 'data', allow_duplicate=True),
     Output('sim-status', 'children', allow_duplicate=True),
     Output('current-sim-time', 'data', allow_duplicate=True),
     Output('simulation-data', 'data', allow_duplicate=True),
     Output('applied-events', 'data', allow_duplicate=True),
     Output('scheduled-events', 'data', allow_duplicate=True)],
    Input('reset-btn', 'n_clicks'),
    State('network-loaded', 'data'),
    prevent_initial_call=True
)
def handle_simulation_reset(n_clicks, network_loaded):
    """Handle simulation reset button."""
    if not n_clicks or not network_loaded:
        return no_update, no_update, no_update, no_update, no_update, no_update

    try:
        env = global_state['env']
        state, edge_feats, edge_status = env.reset(
            global_timestep=global_state.get('timestep_seconds', 3600),
            duration=global_state.get('duration_seconds', 86400)
        )
        agent = env.agent
        agent.reset_episode()

        global_state['rl_state'] = state
        global_state['rl_edge_feats'] = edge_feats
        global_state['rl_edge_status'] = edge_status
        global_state['total_reward'] = 0
        global_state['wn'] = env.simulation._wn
        global_state['agent'] = agent
        global_state['sim_initialized'] = False

        return False, dbc.Alert("Simulation Reset!", color="info"), 0, initialize_simulation_data(), [], []

    except Exception as e:
        return False, dbc.Alert(f"Reset Error: {str(e)}", color="danger"), no_update, no_update, no_update, no_update


@app.callback(
    [Output('step-btn', 'disabled'),
     Output('play-step-btn', 'disabled'),
     Output('pause-step-btn', 'disabled')],
    Input('sim-initialized', 'data')
)
def enable_manual_controls(sim_initialized):
    """Enable Step and Play when simulation ready."""
    disabled_state = not (sim_initialized or False)
    return disabled_state, disabled_state, disabled_state


@app.callback(
    [Output('interactive-play-interval', 'disabled'),
     Output('play-step-btn', 'disabled', allow_duplicate=True),
     Output('pause-step-btn', 'disabled', allow_duplicate=True)],
    [Input('play-step-btn', 'n_clicks'),
     Input('pause-step-btn', 'n_clicks')],
    State('interactive-play-interval', 'disabled'),
    prevent_initial_call=True
)
def control_auto_stepping(play_clicks, pause_clicks, interval_disabled):
    ctx_id = ctx.triggered_id if hasattr(ctx, 'triggered_id') else None
    if ctx_id == 'play-step-btn':
        return False, True, False
    elif ctx_id == 'pause-step-btn':
        return True, False, True
    return interval_disabled, no_update, no_update


@app.callback(
    [Output('current-sim-time', 'data', allow_duplicate=True),
     Output('simulation-data', 'data', allow_duplicate=True),
     Output('applied-events', 'data', allow_duplicate=True),
     Output('scheduled-events', 'data', allow_duplicate=True),
     Output('status-messages-area', 'children', allow_duplicate=True),
     Output('rl-agent-logs', 'data', allow_duplicate=True),
     Output('is-stepping', 'data', allow_duplicate=True),
     Output('last-step-finished', 'data', allow_duplicate=True),
     Output('last-consumed-interval', 'data', allow_duplicate=True)],
    [Input('step-btn', 'n_clicks'),
     Input('interactive-play-interval', 'n_intervals')],
    [State('sim-initialized', 'data'),
     State('current-sim-time', 'data'),
     State('simulation-data', 'data'),
     State('scheduled-events', 'data'),
     State('applied-events', 'data'),
     State('pressure-monitoring-nodes', 'data'),
     State('flow-monitoring-links', 'data'),
     State('rl-agent-logs', 'data'),
     State('is-stepping', 'data'),
     State('last-step-finished', 'data'),
     State('last-consumed-interval', 'data')],
    prevent_initial_call=True
)
def handle_simulation_step(step_clicks, play_intervals, sim_initialized, current_time, sim_data,
                           scheduled_events, applied_events, monitored_nodes, monitored_links, rl_logs,
                           is_stepping, last_finished_ts, last_consumed_interval):
    """Handle simulation step button."""
    triggered_id = ctx.triggered_id if hasattr(ctx, "triggered_id") else None

    if triggered_id not in ["step-btn", "interactive-play-interval"] or not sim_initialized:
        return tuple([no_update] * 9)

    now = time.time()
    if triggered_id == "interactive-play-interval":
        if is_stepping:
            return tuple([no_update] * 9)
        if play_intervals <= (last_consumed_interval or 0):
            return tuple([no_update] * 9)
        if last_finished_ts and (now - float(last_finished_ts) < 2.0):
            return tuple([no_update] * 9)

    try:
        agent = global_state['agent']
        env = global_state['env']
        state = global_state['rl_state']
        edge_feats = global_state['rl_edge_feats']
        edge_status = global_state['rl_edge_status']
        sim = env.simulation
        wn = env.simulation._wn

        current_time = current_time or 0
        sim_data = sim_data or initialize_simulation_data()
        scheduled_events = scheduled_events or []
        applied_events = applied_events or []
        new_applied_events = list(applied_events)
        new_scheduled_events = list(scheduled_events)
        new_sim_data = dict(sim_data)
        new_log_lines = list(rl_logs or [])

        # Apply scheduled events
        events_to_apply = [e for e in new_scheduled_events if e.get('scheduled_time', e.get('time', 0)) <= current_time]
        status_messages = []
        for event in events_to_apply:
            success, message = apply_event_to_simulator(sim, wn, event)
            if success:
                new_applied_events.append(event)
                new_scheduled_events.remove(event)

        # Run simulation step
        with torch.no_grad():
            success, new_sim_time, message, new_state, new_edge_feats, new_edge_status, reward, action = run_simulation_step(
                sim, wn, agent, env, state, edge_feats, edge_status
            )

        u, v = agent.valid_edges[action]
        if action == agent.valid_edges.shape[0]:
            action_message = "Action: No operation"
        else:
            link_name = env.edge_map[(u, v)]
            status = env.simulation._wn.get_link(link_name).status
            action_message = f"Action: {'Closed' if status == LinkStatus.Closed else 'Opened'} pipe {link_name}"

        current_time = new_sim_time
        new_sim_data['time'].append(new_sim_time)

        global_state['rl_state'] = new_state
        global_state['rl_edge_feats'] = new_edge_feats
        global_state['rl_edge_status'] = new_edge_status
        global_state['total_reward'] += reward

        ts = datetime.datetime.now().strftime("%H:%M:%S")
        log_line = f"{ts} | reward={reward:.4f} | total={global_state['total_reward']:.4f} | {action_message}"
        new_log_lines.append(log_line)

        monitored_nodes = monitored_nodes or list(wn.node_name_list)[:5]
        monitored_links = monitored_links or list(wn.link_name_list)[:5]
        collect_simulation_data(wn, monitored_nodes, monitored_links, new_sim_data)

        finished_ts = time.time()
        consumed_interval = play_intervals if triggered_id == "interactive-play-interval" else (last_consumed_interval or 0)

        return (current_time, new_sim_data, new_applied_events, new_scheduled_events, status_messages, new_log_lines,
                False, finished_ts, consumed_interval)

    except Exception as e:
        error_msg = dbc.Alert(f"Step error: {str(e)}", color="danger", dismissable=True)
        return no_update, no_update, no_update, no_update, [error_msg], no_update, no_update, no_update, no_update


@app.callback(
    Output('simulation-progress-display', 'children'),
    [Input('sim-initialized', 'data'),
     Input('current-sim-time', 'data'),
     Input('simulation-data', 'data'),
     Input('simulation-duration-hours', 'data'),
     Input('simulation-timestep-minutes', 'data')],
    prevent_initial_call=True
)
def update_simulation_progress(sim_initialized, current_time, sim_data, duration_hours, timestep_minutes):
    """Display simulation progress."""
    if not sim_initialized:
        return dbc.Alert("Initialize simulation to see progress", color="info", className="text-center")

    try:
        total_duration_seconds = (duration_hours or 24) * 3600
        timestep_seconds = (timestep_minutes or 60) * 60
        current_time = current_time or 0

        time_progress = min(current_time / total_duration_seconds, 1.0)
        completed_steps = len((sim_data or {}).get('time', []))
        planned_total_steps = int(total_duration_seconds / timestep_seconds)

        current_time_display = str(datetime.timedelta(seconds=int(current_time)))
        total_time_display = str(datetime.timedelta(seconds=int(total_duration_seconds)))

        return [
            html.H6("Simulation Progress", className="text-primary mb-3"),
            dbc.Row([
                dbc.Col([html.H6(f"{time_progress*100:.1f}%", className="text-success mb-0"), html.Small("Complete")], width=3),
                dbc.Col([html.H6(f"{completed_steps}", className="text-primary mb-0"), html.Small("Steps Done")], width=3),
                dbc.Col([html.H6(current_time_display, className="text-info mb-0"), html.Small("Current Time")], width=3),
                dbc.Col([html.H6(str(planned_total_steps - completed_steps), className="text-warning mb-0"), html.Small("Remaining")], width=3)
            ], className="mb-3"),
            dbc.Progress(value=time_progress*100, label=f"{time_progress*100:.1f}%", className="mb-2")
        ]

    except Exception as e:
        return dbc.Alert(f"Error: {str(e)}", color="danger")


@app.callback(
    Output('simulation-results-container', 'children'),
    [Input('simulation-data', 'data'),
     Input('current-sim-time', 'data'),
     Input('sim-initialized', 'data'),
     Input('pressure-monitoring-nodes', 'data'),
     Input('flow-monitoring-links', 'data'),
     Input('network-metadata', 'data')],
    prevent_initial_call=True
)
def update_simulation_results(sim_data, current_time, sim_initialized, monitored_nodes, monitored_links, metadata):
    """Update monitoring charts."""
    if not sim_initialized:
        return dbc.Alert("Initialize simulation to see monitoring charts", color="info")

    try:
        available_nodes = metadata.get('node_names', []) if metadata else []
        available_links = metadata.get('link_names', []) if metadata else []

        fig_pressure = create_simple_monitoring_chart(available_nodes, monitored_nodes or [], "pressure", sim_data)
        fig_flow = create_simple_monitoring_chart(available_links, monitored_links or [], "flow", sim_data)

        return [
            dbc.Row([
                dbc.Col([html.H4("Real-Time Monitoring", className="text-primary")], width=8),
                dbc.Col([html.H6(f"Time: {datetime.timedelta(seconds=int(current_time or 0))}", className="text-muted text-end")], width=4)
            ], className="mb-3"),
            dbc.Row([
                dbc.Col([dcc.Graph(figure=fig_pressure, style={"height": "350px"})], width=6),
                dbc.Col([dcc.Graph(figure=fig_flow, style={"height": "350px"})], width=6)
            ])
        ]

    except Exception as e:
        return dbc.Alert(f"Error: {str(e)}", color="danger")


# ============================================
# BATCH MODE - EVENTS LOADING
# ============================================

@app.callback(
    [Output('batch-events', 'data'),
     Output('batch-metadata', 'data'),
     Output('status-messages-area', 'children', allow_duplicate=True)],
    Input('load-events-btn', 'n_clicks'),
    State('example-events-select', 'value'),
    prevent_initial_call=True
)
def load_example_events(n_clicks, example_file):
    """Load example events file."""
    if not n_clicks:
        return no_update, no_update, no_update

    try:
        events_path = os.path.join(os.path.dirname(__file__), 'events', example_file)
        if not os.path.exists(events_path):
            return [], {}, dbc.Alert(f"Events file not found: {example_file}", color="danger")

        with open(events_path, 'r') as f:
            data = json.load(f)

        events = data.get('events', data if isinstance(data, list) else [])
        metadata = data.get('metadata', {})

        return events, metadata, dbc.Alert(f"Loaded {len(events)} events!", color="success", dismissable=True)

    except Exception as e:
        return [], {}, dbc.Alert(f"Error loading events: {str(e)}", color="danger")


# ============================================
# MAIN ENTRY POINT
# ============================================

if __name__ == '__main__':
    print("Starting Water Network Simulator (Modular Version)")
    print("")
    print("Modular structure:")
    print("  dashboard/layout/     - UI layouts")
    print("  dashboard/callbacks/  - Dash callbacks")
    print("  dashboard/state/      - State management")
    print("  dashboard/helpers/    - Utility functions")
    print("")
    app.run(debug=False, host="0.0.0.0")
