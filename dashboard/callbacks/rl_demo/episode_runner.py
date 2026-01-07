"""
RL Demo Episode Runner

Main callback for running RL demo episodes.
"""

import math
import datetime

from dash import dcc, html, Input, Output, State, callback, no_update

from dashboard.state.global_state import global_state
from .visualization import create_rl_demo_visualization


@callback(
    [Output('rl-demo-state', 'data'),
     Output('rl-demo-episode-count', 'data'),
     Output('rl-demo-step-count', 'data'),
     Output('rl-demo-total-reward', 'data'),
     Output('rl-demo-leak-nodes', 'data'),
     Output('rl-demo-demanding-nodes', 'data'),
     Output('rl-demo-closed-links', 'data'),
     Output('rl-demo-last-action', 'data'),
     Output('rl-demo-wait-counter', 'data'),
     Output('rl-demo-logs', 'data'),
     Output('rl-demo-network-container', 'children'),
     Output('rl-demo-global-feats', 'data'),
     Output('rl-demo-episode-display', 'children'),
     Output('rl-demo-step-display', 'children'),
     Output('rl-demo-reward-display', 'children'),
     Output('rl-demo-state-badge', 'children'),
     Output('rl-demo-state-badge', 'color')],
    Input('rl-demo-interval', 'n_intervals'),
    [State('rl-demo-running', 'data'),
     State('rl-demo-state', 'data'),
     State('rl-demo-episode-count', 'data'),
     State('rl-demo-step-count', 'data'),
     State('rl-demo-total-reward', 'data'),
     State('rl-demo-leak-nodes', 'data'),
     State('rl-demo-demanding-nodes', 'data'),
     State('rl-demo-closed-links', 'data'),
     State('rl-demo-wait-counter', 'data'),
     State('rl-demo-wait-steps-input', 'value'),
     State('rl-demo-max-steps-input', 'value'),
     State('rl-demo-logs', 'data'),
     State('rl-demo-global-feats', 'data')],
    prevent_initial_call=True
)
def rl_demo_step(n_intervals, running, state, episode_count, step_count, total_reward,
                 leak_nodes, demanding_nodes, closed_links, wait_counter, wait_steps_config,
                 max_steps_config, logs, global_feats_stored):
    """Main RL Demo step - runs the state machine."""

    if not running:
        return [no_update] * 17

    env = global_state.get('rl_demo_env')
    agent = global_state.get('rl_demo_agent')

    if env is None or agent is None:
        return [no_update] * 17

    timestamp = datetime.datetime.now().strftime('%H:%M:%S')
    new_logs = list(logs) if logs else []

    # State badge colors
    state_colors = {
        'IDLE': 'secondary',
        'RESET': 'info',
        'ADD_DEMANDS': 'primary',
        'WAITING': 'warning',
        'LEAK_START': 'danger',
        'ISOLATING': 'danger',
        'SUCCESS': 'success',
        'FAILED': 'dark'
    }

    try:
        # State machine logic
        if state == 'RESET':
            # Reset environment - this adds random leak and demands automatically
            obs = env.reset()
            state_arr, edge_feats, edge_status, global_feats = obs

            # Store observation in global state
            global_state['rl_demo_state'] = state_arr
            global_state['rl_demo_edge_feats'] = edge_feats
            global_state['rl_demo_edge_status'] = edge_status
            global_state['rl_demo_global_feats'] = global_feats

            # Get leak and demand info from environment
            leak_nodes_list = list(env.leak_nodes) if hasattr(env, 'leak_nodes') else []
            demand_nodes_list = list(env.demanding_nodes) if hasattr(env, 'demanding_nodes') else []

            new_logs.append(f"[{timestamp}] RESET: Episode {episode_count + 1} started")
            new_logs.append(f"[{timestamp}] Leak at: {leak_nodes_list}")
            new_logs.append(f"[{timestamp}] Demands at: {demand_nodes_list}")

            # Create visualization
            wn = env.simulation._wn
            fig = create_rl_demo_visualization(wn, leak_nodes_list, [], demand_nodes_list, None)

            return (
                'ISOLATING',  # Skip to isolating since reset() adds leak
                episode_count + 1,
                0,
                0.0,
                leak_nodes_list,
                demand_nodes_list,
                [],
                None,
                0,
                new_logs,
                dcc.Graph(
                    figure=fig,
                    id='rl-demo-network-graph',
                    config={"responsive": True, "scrollZoom": True, "displayModeBar": True},
                    style={"height": "750px", "width": "100%"}
                ),
                global_feats.tolist() if hasattr(global_feats, 'tolist') else list(global_feats),
                str(episode_count + 1),
                '0',
                '0.00',
                'ISOLATING',
                state_colors['ISOLATING']
            )

        elif state == 'ISOLATING':
            # Get current observation from global state
            state_arr = global_state.get('rl_demo_state')
            edge_feats = global_state.get('rl_demo_edge_feats')
            edge_status = global_state.get('rl_demo_edge_status')
            global_feats = global_state.get('rl_demo_global_feats')

            if state_arr is None:
                return [no_update] * 17

            # Agent selects action (training=True for exploration mode)
            action = agent.act(state_arr, edge_feats, edge_status, global_feats, training=False)

            # Execute step
            info = env.step(action)

            if info is None:
                new_logs.append(f"[{timestamp}] ERROR: Simulation step failed")
                return (
                    'FAILED', episode_count, step_count, total_reward,
                    leak_nodes, demanding_nodes, closed_links, None, 0,
                    new_logs, no_update, no_update,
                    str(episode_count), str(step_count), f'{total_reward:.2f}',
                    'FAILED', 'dark'
                )

            (next_state, next_edge_feats, next_edge_status, next_global_feats) = info.observation
            reward = info.reward
            done = info.done

            # Handle NaN reward
            if math.isnan(reward):
                reward = -1.0

            # Update global state
            global_state['rl_demo_state'] = next_state
            global_state['rl_demo_edge_feats'] = next_edge_feats
            global_state['rl_demo_edge_status'] = next_edge_status
            global_state['rl_demo_global_feats'] = next_global_feats

            # Track action
            new_closed_links = list(closed_links) if closed_links else []
            last_action_link = None

            if action != env.no_op_action:
                # Get link name from action
                u, v = env.agent.valid_edges[action]
                link_name = env.edge_map.get((u, v)) or env.edge_map.get((v, u))
                if link_name and link_name not in new_closed_links:
                    new_closed_links.append(link_name)
                    last_action_link = link_name
                    new_logs.append(f"[{timestamp}] ACTION: Closed pipe {link_name} | reward={reward:.3f}")
                elif link_name:
                    new_logs.append(f"[{timestamp}] ACTION: Toggled pipe {link_name} | reward={reward:.3f}")
                    last_action_link = link_name
            else:
                new_logs.append(f"[{timestamp}] ACTION: No-op | reward={reward:.3f}")

            # Handle NaN in total reward calculation
            if math.isnan(total_reward):
                total_reward = 0.0
            new_total_reward = total_reward + reward
            new_step_count = step_count + 1

            # Check termination conditions
            demand_sat = 1.0 - next_global_feats[0] if len(next_global_feats) > 0 else 1.0
            wrong_iso = next_global_feats[2] if len(next_global_feats) > 3 else 0

            leak_rate = env._compute_average_leak(env.simulation.extract_snapshot(scale_values=True))

            # Handle NaN values
            if leak_rate is None or (isinstance(leak_rate, float) and math.isnan(leak_rate)):
                leak_rate = 0.0
            if demand_sat is None or (isinstance(demand_sat, float) and math.isnan(demand_sat)):
                demand_sat = 1.0
            if wrong_iso is None or (isinstance(wrong_iso, float) and math.isnan(wrong_iso)):
                wrong_iso = 0.0

            # Clamp values
            leak_rate = max(0.0, min(1.0, float(leak_rate)))
            demand_sat = max(0.0, min(1.0, float(demand_sat)))
            wrong_iso = max(0.0, min(1.0, float(wrong_iso)))

            if math.isnan(new_total_reward):
                new_total_reward = 0.0

            leak_isolated = leak_rate < 0.01

            if leak_isolated or done:
                next_state_machine = 'SUCCESS'
                new_logs.append(f"[{timestamp}] SUCCESS: Leak isolated in {new_step_count} steps! Total reward: {new_total_reward:.2f}")
            elif new_step_count >= max_steps_config:
                next_state_machine = 'FAILED'
                new_logs.append(f"[{timestamp}] FAILED: Max steps ({new_step_count}) reached. Total reward: {new_total_reward:.2f}")
            else:
                next_state_machine = 'ISOLATING'

            # Create visualization
            wn = env.simulation._wn
            fig = create_rl_demo_visualization(wn, leak_nodes, new_closed_links, demanding_nodes, last_action_link)

            return (
                next_state_machine,
                episode_count,
                new_step_count,
                new_total_reward,
                leak_nodes,
                demanding_nodes,
                new_closed_links,
                last_action_link,
                wait_counter,
                new_logs,
                dcc.Graph(
                    figure=fig,
                    id='rl-demo-network-graph',
                    config={"responsive": True, "scrollZoom": True, "displayModeBar": True},
                    style={"height": "750px", "width": "100%"}
                ),
                next_global_feats.tolist() if hasattr(next_global_feats, 'tolist') else list(next_global_feats),
                str(episode_count),
                str(new_step_count),
                f'{new_total_reward:.2f}',
                next_state_machine,
                state_colors.get(next_state_machine, 'secondary')
            )

        elif state in ['SUCCESS', 'FAILED']:
            # Wait a moment then reset
            new_wait = wait_counter + 1
            if new_wait >= 3:  # Wait 3 seconds
                new_logs.append(f"[{timestamp}] Starting new episode...")
                return (
                    'RESET',
                    episode_count,
                    0,
                    0.0,
                    [],
                    [],
                    [],
                    None,
                    0,
                    new_logs,
                    no_update,
                    no_update,
                    str(episode_count),
                    '0',
                    '0.00',
                    'RESET',
                    state_colors['RESET']
                )
            return (
                state,
                episode_count,
                step_count,
                total_reward,
                leak_nodes,
                demanding_nodes,
                closed_links,
                None,
                new_wait,
                logs,
                no_update,
                no_update,
                str(episode_count),
                str(step_count),
                f'{total_reward:.2f}',
                state,
                state_colors.get(state, 'secondary')
            )

    except Exception as e:
        import traceback
        print(f"RL Demo callback error: {e}")
        traceback.print_exc()
        new_logs = logs if logs else []
        new_logs.append(f"[{timestamp}] ERROR: {str(e)}")
        return (
            'FAILED',
            episode_count,
            step_count,
            total_reward,
            leak_nodes,
            demanding_nodes,
            closed_links,
            None,
            0,
            new_logs,
            no_update,
            no_update,
            str(episode_count),
            str(step_count),
            f'{total_reward:.2f}',
            'ERROR',
            'danger'
        )

    return [no_update] * 17
