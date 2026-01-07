"""
RL Demo Visualization

Functions for creating RL demo network visualizations.
"""

import plotly.graph_objects as go


def create_rl_demo_visualization(wn, leak_nodes, closed_links, demand_nodes, last_action_link):
    """Create network visualization with RL demo highlighting."""

    # Get coordinates
    pos = {}
    for name in wn.node_name_list:
        node = wn.get_node(name)
        pos[name] = node.coordinates

    # Create figure
    fig = go.Figure()

    # Draw all links first (background)
    for link_name in wn.link_name_list:
        link = wn.get_link(link_name)
        start_node = link.start_node_name
        end_node = link.end_node_name

        if start_node in pos and end_node in pos:
            x0, y0 = pos[start_node]
            x1, y1 = pos[end_node]

            # Determine link color and width
            if link_name == last_action_link:
                color = 'yellow'
                width = 8
            elif closed_links and link_name in closed_links:
                color = 'orange'
                width = 5
            else:
                color = 'lightgray'
                width = 3

            fig.add_trace(go.Scatter(
                x=[x0, x1, None],
                y=[y0, y1, None],
                mode='lines',
                line=dict(color=color, width=width),
                hoverinfo='text',
                hovertext=f'Link: {link_name}',
                showlegend=False
            ))

    # Draw nodes
    node_x, node_y, node_color, node_size, node_text = [], [], [], [], []
    for name in wn.node_name_list:
        if name in pos:
            x, y = pos[name]
            node_x.append(x)
            node_y.append(y)

            # Determine node appearance
            if leak_nodes and name in leak_nodes:
                node_color.append('red')
                node_size.append(26)
                node_text.append(f'LEAK: {name}')
            elif demand_nodes and name in demand_nodes:
                node_color.append('blue')
                node_size.append(20)
                node_text.append(f'Demand: {name}')
            else:
                node_color.append('lightblue')
                node_size.append(14)
                node_text.append(f'Node: {name}')

    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode='markers+text',
        marker=dict(
            size=node_size,
            color=node_color,
            line=dict(width=1, color='darkgray')
        ),
        text=[n.split(':')[-1].strip() if ':' in n else '' for n in node_text],
        textposition='top center',
        textfont=dict(size=10),
        hovertext=node_text,
        hoverinfo='text',
        showlegend=False
    ))

    fig.update_layout(
        showlegend=False,
        hovermode='closest',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, autorange=True),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, autorange=True),
        margin=dict(l=20, r=20, t=20, b=20),
        height=750,
        autosize=True,
        plot_bgcolor='white'
    )

    return fig
