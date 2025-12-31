"""
Global State Management

This module contains the global state dictionary for storing
non-serializable objects like WNTR network objects and simulators.

These objects cannot be stored in dcc.Store components because
they are not JSON-serializable.
"""

# Global variables to store actual WNTR objects (can't serialize these)
global_state = {
    'wn': None,
    'sim': None,

    # RL integration (Interactive mode)
    'env': None,
    'agent': None,
    'rl_state': None,
    'rl_edge_feats': None,
    'rl_edge_status': None,
    'total_reward': 0.0,

    # RL Demo mode (uses Dyn-WNTR-GDRL-main environment)
    'rl_demo_env': None,
    'rl_demo_agent': None,
    'rl_demo_state': None,
    'rl_demo_edge_feats': None,
    'rl_demo_edge_status': None,
    'rl_demo_global_feats': None,
}
