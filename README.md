# Dynamic Water Network Simulation Tool

A web-based application for simulating and analyzing water distribution networks. It provides an interactive interface for running simulations, visualizing results, and evaluating network performance under various conditions including leak detection using reinforcement learning.

## Features

- **Interactive Network Visualization**: Explore the water network topology with an interactive map that displays nodes, pipes, and other components.
- **Dynamic Simulation**: Run hydraulic simulations and observe the network's behavior over time.
- **Scenario Management**: Create and manage different simulation scenarios by defining events such as pipe breaks, demand changes, and pump failures.
- **Results Analysis**: Visualize simulation results, including pressure, flow, and water quality, through dynamic charts and color-coded network maps.
- **Batch Processing**: Automate the simulation of multiple scenarios using predefined event files in JSON format.
- **RL Demo Mode**: Watch a reinforcement learning agent automatically detect and isolate leaks in the water network in real-time.
- **Modular Architecture**: Clean, maintainable codebase with separated concerns for layouts, callbacks, state management, and utilities.

## Installation

To run the application locally, you'll need Python 3.8 or higher.

1. **Clone the repository**:

    ```bash
    git clone https://github.com/altunumut24/Dyn-WNTR
    cd Dyn-WNTR
    ```

2. **Create and activate a virtual environment**:

    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3. **Install the dependencies**:

    ```bash
    pip install -r requirements.txt
    ```

## Running the Application

Once you've installed the dependencies, start the application:

```bash
python dash_network_app.py
```

This will launch a local development server. Access the application at `http://127.0.0.1:8050`.

## Application Modes

### Interactive Mode
- Load water network models (.inp files)
- Add events (leaks, pipe closures, demand changes) interactively
- Run step-by-step or continuous simulations
- Monitor pressure, flow, and other hydraulic parameters in real-time

### Batch Simulator Mode
- Load predefined event scenarios from JSON files
- Run automated batch simulations
- Compare results across multiple scenarios

### RL Demo Mode
- Load pre-trained reinforcement learning agent
- Watch the agent detect and isolate leaks automatically
- Visualize agent actions (pipe closures) in real-time
- Monitor performance metrics (success rate, episode length, rewards)
- Supports multiple network topologies (5x5 Grid, 10x10 Grid, 20x20 Branched, etc.)

## Project Structure

```
Dyn-WNTR/
├── dash_network_app.py         # Main application entry point
├── app_instance.py             # Shared Dash app instance
├── dashboard/                  # Modular dashboard components
│   ├── layout/                 # UI layouts
│   │   ├── main_layout.py      # Main app layout
│   │   ├── interactive.py      # Interactive mode layout
│   │   ├── batch.py            # Batch mode layout
│   │   ├── rl_demo.py          # RL Demo mode layout
│   │   └── components.py       # Shared UI components
│   ├── callbacks/              # Dash callbacks by mode
│   │   ├── interactive/        # Interactive mode callbacks
│   │   ├── batch/              # Batch mode callbacks
│   │   └── rl_demo/            # RL Demo callbacks
│   │       ├── initialization.py
│   │       ├── episode_runner.py
│   │       └── visualization.py
│   ├── state/                  # State management
│   │   ├── global_state.py     # Non-serializable state (envs, agents)
│   │   └── stores.py           # dcc.Store component definitions
│   └── helpers/                # Utility functions
│       └── graph_utils.py      # Chart and visualization helpers
├── modules/                    # Core simulation modules
│   ├── config.py               # Configuration settings
│   ├── simulation.py           # Simulation logic
│   ├── visualization.py        # Network visualization
│   ├── dash_ui_components.py   # UI component builders
│   └── rl/                     # RL integration modules
│       ├── agents/             # Agent wrapper for UI
│       └── envs/               # Environment wrapper for UI
├── Dyn-WNTR-GDRL-main/         # RL training framework
│   └── s2v_wdn_dqn/            # Structure2Vec DQN implementation
│       ├── agents/             # Dueling Double DQN agent
│       │   └── dqn_agent.py    # Agent with noisy exploration
│       ├── envs/               # Water network RL environment
│       │   └── wdn_env.py      # WDN environment for leak isolation
│       ├── models/             # Pre-trained model weights
│       └── nodes_and_inps/     # Network topology files
├── wntr/                       # Modified WNTR library
│   └── sim/
│       └── interactive_network_simulator.py  # Interactive simulation
├── assets/                     # Static assets (CSS, JS)
├── results/                    # Simulation results storage
├── *.inp                       # EPANET network input files
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## RL Agent Details

The RL Demo uses a **Dueling Double DQN** agent with:
- **Structure2Vec (S2V)** graph neural network for state representation
- **Noisy exploration** for better exploration during training
- **Experience replay** for stable learning

The agent is trained to isolate leaks by closing pipes strategically while:
- Minimizing leak flow rate
- Maintaining demand satisfaction
- Avoiding unnecessary pipe closures

### Supported Networks for RL Demo
- 5x5 Grid (25 nodes, 40 pipes) - Fast testing
- 10x10 Grid (100 nodes, 180 pipes)
- 20x20 Branched (400 nodes, 770+ pipes) - Default
- STAR6, NET_2, NET_3, NET_4, L-TOWN, CSA networks

## Dependencies

Main dependencies:
- **Dash**: Python framework for building analytical web applications
- **WNTR**: Water Network Tool for Resilience (modified version included)
- **Plotly**: Interactive charting and visualizations
- **Pandas/NumPy**: Data manipulation and analysis
- **PyTorch**: Deep learning framework for RL agent
- **NetworkX**: Graph operations for network analysis

For a complete list, see `requirements.txt`.

## Architecture

The application uses a modular architecture:

1. **Layout Layer** (`dashboard/layout/`): Defines UI components for each mode
2. **Callback Layer** (`dashboard/callbacks/`): Handles user interactions and updates
3. **State Layer** (`dashboard/state/`): Manages application state
4. **Helper Layer** (`dashboard/helpers/`): Utility functions for charts and data processing
5. **Simulation Layer** (`modules/`): Core simulation and visualization logic

This separation enables:
- Easy maintenance and testing
- Clear code organization by feature
- Reusable components across modes

## Contributing

Contributions are welcome! Please fork the repository, make your changes, and submit a pull request.
