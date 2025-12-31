"""
Graph Utility Functions

This module contains utility functions for creating and manipulating
network graphs and monitoring charts.
"""

import plotly.graph_objects as go
import numpy as np


def create_simple_monitoring_chart(elements, selected_elements, chart_type="pressure", sim_data=None):
    """Create monitoring chart with selected elements - from plotly_restyle_test.py"""

    fig = go.Figure()

    if chart_type == "pressure":
        chart_title = f"Pressure Monitoring ({len(selected_elements)} nodes)"
        y_label = "Pressure (m)"
        base_value = 30
        data_key = "pressures"
    else:
        chart_title = f"Flow Monitoring ({len(selected_elements)} links)"
        y_label = "Flow (m³/s)"
        base_value = 0.5
        data_key = "flows"

    # Colors for traces
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

    # Add traces for selected elements
    for i, element in enumerate(selected_elements):
        if element in elements:
            element_index = elements.index(element)

            # Use real simulation data if available, otherwise generate sample data
            if sim_data and 'time' in sim_data and data_key in sim_data:
                time_data = list(sim_data['time'])
                element_series = sim_data[data_key].get(element, None)
                if element_series is not None and len(element_series) == len(time_data):
                    y_data = element_series
                else:
                    # fallback to base pattern if lengths mismatch
                    y_data = [base_value + element_index*2 + 0.1*t for t in time_data]
            else:
                # Generate sample data for demonstration
                time_data = list(range(24))
                y_data = [base_value + element_index*2 + 0.1*t + 0.5*np.sin(t*0.5) for t in time_data]

            fig.add_trace(go.Scatter(
                x=time_data,
                y=y_data,
                mode='lines+markers',
                name=f"{element}",
                line=dict(color=colors[element_index % len(colors)], width=2),
                marker=dict(size=4, color=colors[element_index % len(colors)],
                          line=dict(width=1, color='white')),
                hovertemplate=f"<b>{element}</b><br>" +
                            f"Time: %{{x}}<br>" +
                            f"{y_label}: %{{y:.2f}}<br>" +
                            "<extra></extra>"
            ))

    # Update layout with professional styling
    fig.update_layout(
        title=dict(
            text=chart_title,
            x=0.5,
            font=dict(size=16, family="Arial")
        ),
        xaxis_title="Time (hours)",
        yaxis_title=y_label,
        template="plotly_white",
        height=400,
        showlegend=True,
        legend=dict(
            x=1.01,
            y=1,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1
        ),
        margin=dict(t=60, l=50, r=100, b=50)
    )

    return fig


def create_interactive_selection_plots(available_nodes, available_links, monitored_nodes, monitored_links):
    """Create interactive plots for selecting nodes and links to monitor."""

    # Node selection plot
    node_selection_fig = go.Figure()
    for i, node in enumerate(available_nodes):
        color = 'darkgreen' if node in (monitored_nodes or []) else 'lightblue'
        marker_size = 15 if node in (monitored_nodes or []) else 10
        node_selection_fig.add_trace(go.Scatter(
            x=[i % 8],  # 8 columns
            y=[i // 8],
            mode='markers+text',
            marker=dict(size=marker_size, color=color, line=dict(width=2, color='white')),
            text=node,
            textposition='middle center',
            textfont=dict(size=8, color='white' if node in (monitored_nodes or []) else 'black'),
            name=node,
            customdata=[node],
            hovertemplate=f"<b>Node: {node}</b><br>Click to toggle monitoring<br>Status: {'Monitored' if node in (monitored_nodes or []) else 'Available'}<extra></extra>",
            showlegend=False
        ))

    node_selection_fig.update_layout(
        title="Click Nodes to Add/Remove from Pressure Monitoring",
        title_font_size=14,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        height=250,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor='#f8f9fa'
    )

    # Link selection plot
    link_selection_fig = go.Figure()
    for i, link in enumerate(available_links):
        color = 'darkred' if link in (monitored_links or []) else 'lightcoral'
        marker_size = 15 if link in (monitored_links or []) else 10
        link_selection_fig.add_trace(go.Scatter(
            x=[i % 8],  # 8 columns
            y=[i // 8],
            mode='markers+text',
            marker=dict(size=marker_size, color=color, symbol='square', line=dict(width=2, color='white')),
            text=link,
            textposition='middle center',
            textfont=dict(size=8, color='white' if link in (monitored_links or []) else 'black'),
            name=link,
            customdata=[link],
            hovertemplate=f"<b>Link: {link}</b><br>Click to toggle monitoring<br>Status: {'Monitored' if link in (monitored_links or []) else 'Available'}<extra></extra>",
            showlegend=False
        ))

    link_selection_fig.update_layout(
        title="Click Links to Add/Remove from Flow Monitoring",
        title_font_size=14,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
        height=250,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor='#f8f9fa'
    )

    return node_selection_fig, link_selection_fig


def render_rl_log(log_lines):
    """Render RL agent log lines."""
    from dash import html

    if not log_lines:
        return html.Div("No logs yet.", className="text-muted")
    # Join lines with newline and render in <pre> to preserve formatting
    return html.Pre("\n".join(log_lines))
