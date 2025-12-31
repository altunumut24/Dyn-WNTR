"""
dcc.Store Components

This module contains all dcc.Store component definitions
for managing session state in the Dash application.
"""

from dash import dcc
from modules.simulation import initialize_simulation_data
from modules.config import INP_FILE


def create_stores():
    """Create all dcc.Store components for state management."""
    return [
        # Core network and simulation state
        dcc.Store(id='network-loaded', data=False),
        dcc.Store(id='current-inp-file', data=INP_FILE),
        dcc.Store(id='sim-initialized', data=False),

        # User interface selections
        dcc.Store(id='selected-nodes', data=[]),
        dcc.Store(id='selected-links', data=[]),
        dcc.Store(id='current-element', data=None),

        # Event management
        dcc.Store(id='scheduled-events', data=[]),
        dcc.Store(id='applied-events', data=[]),
        dcc.Store(id='current-sim-time', data=0),
        dcc.Store(id='simulation-data', data=initialize_simulation_data()),
        dcc.Store(id='event-notification-store', data=None),

        # Monitoring selections
        dcc.Store(id='pressure-monitoring-nodes', data=[]),
        dcc.Store(id='flow-monitoring-links', data=[]),

        # Simulation planning
        dcc.Store(id='simulation-duration-hours', data=24),
        dcc.Store(id='simulation-timestep-minutes', data=60),

        # Network metadata
        dcc.Store(id='network-metadata', data={}),

        # Batch simulation stores
        dcc.Store(id='batch-events', data=[]),
        dcc.Store(id='batch-metadata', data={}),
        dcc.Store(id='batch-animation-running', data=False),
        dcc.Store(id='batch-current-time', data=0),
        dcc.Store(id='batch-simulation-data', data=initialize_simulation_data()),
        dcc.Store(id='batch-applied-events', data=[]),
        dcc.Store(id='batch-animation-speed', data=1.0),

        # Real-time monitoring refresh interval
        dcc.Interval(
            id='monitoring-refresh-interval',
            interval=30*1000,  # 30 seconds in milliseconds
            n_intervals=0,
            disabled=False
        ),

        # Label visibility control
        dcc.Store(id='show-labels-always', data=True),

        # View mode control (dual vs single)
        dcc.Store(id='view-mode', data='dual'),
        dcc.Store(id='batch-view-mode', data='dual'),

        # RL agent log store (list of strings)
        dcc.Store(id='rl-agent-logs', data=[]),

        dcc.Store(id='is-stepping', data=False),          # True while a step is running
        dcc.Store(id='last-step-finished', data=0.0),     # time.time() when the last step ended
        dcc.Store(id='last-consumed-interval', data=0),   # last n_intervals we've actually consumed

        # RL Demo Mode stores
        dcc.Store(id='rl-demo-running', data=False),
        dcc.Store(id='rl-demo-state', data='IDLE'),  # IDLE, RESET, ADD_DEMANDS, WAITING, LEAK_START, ISOLATING, SUCCESS, FAILED
        dcc.Store(id='rl-demo-episode-count', data=0),
        dcc.Store(id='rl-demo-step-count', data=0),
        dcc.Store(id='rl-demo-total-reward', data=0.0),
        dcc.Store(id='rl-demo-leak-nodes', data=[]),
        dcc.Store(id='rl-demo-demanding-nodes', data=[]),
        dcc.Store(id='rl-demo-closed-links', data=[]),
        dcc.Store(id='rl-demo-last-action', data=None),
        dcc.Store(id='rl-demo-wait-counter', data=0),
        dcc.Store(id='rl-demo-wait-target', data=5),
        dcc.Store(id='rl-demo-logs', data=[]),
        dcc.Store(id='rl-demo-network-loaded', data=False),
        dcc.Store(id='rl-demo-global-feats', data=None),
        dcc.Store(id='rl-demo-episode-history', data=[]),  # Track episode stats
        dcc.Interval(id='rl-demo-interval', interval=1000, n_intervals=0, disabled=True),
    ]
