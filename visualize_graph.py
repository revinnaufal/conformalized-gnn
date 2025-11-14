"""
Visualize graph structure of regression datasets
"""
import argparse
import pandas as pd
import torch
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='county_education_2012', 
                    choices=['Anaheim', 'ChicagoSketch', 'county_education_2012', 
                            'county_election_2016', 'county_income_2012', 
                            'county_unemployment_2012', 'twitch_PTBR'])
parser.add_argument('--max_nodes', type=int, default=100, 
                    help='Maximum number of nodes to visualize (for performance)')
parser.add_argument('--layout', type=str, default='spring', 
                    choices=['spring', 'circular', 'kamada_kawai', 'spectral'],
                    help='Graph layout algorithm')
parser.add_argument('--show_labels', action='store_true', 
                    help='Show node labels colored by target value')
parser.add_argument('--save', type=str, default=None,
                    help='Save figure to file (e.g., graph.png)')
args = parser.parse_args()

# Load dataset
print(f'Loading {args.dataset} dataset...')
edges = pd.read_csv(f'./dataset_regression/{args.dataset}_edge_list.txt', sep='\t', header=None) - 1
feats = pd.read_csv(f'./dataset_regression/{args.dataset}_features.txt', sep='\t', header=None)
labels = pd.read_csv(f'./dataset_regression/{args.dataset}_labels.txt', sep='\t', header=None)

edge_index = torch.tensor(edges[[0, 1]].values.T, dtype=torch.long)
x = torch.tensor(feats.values, dtype=torch.float)
y = torch.tensor(labels.values, dtype=torch.float).squeeze()

data = Data(x=x, edge_index=edge_index, y=y)

# Print statistics
num_nodes = data.x.shape[0]
num_edges = data.edge_index.shape[1]
num_features = data.x.shape[1]

print(f'\nDataset Statistics:')
print(f'  Number of nodes: {num_nodes}')
print(f'  Number of edges: {num_edges}')
print(f'  Number of features per node: {num_features}')
print(f'  Average degree: {num_edges / num_nodes:.2f}')
print(f'  Target (y) range: [{y.min():.2f}, {y.max():.2f}]')
print(f'  Target (y) mean: {y.mean():.2f}, std: {y.std():.2f}')

# Sample nodes if dataset is large
if num_nodes > args.max_nodes:
    print(f'\nDataset is large ({num_nodes} nodes). Sampling {args.max_nodes} nodes for visualization...')
    # Sample nodes and their connected subgraph
    sampled_nodes = np.random.choice(num_nodes, args.max_nodes, replace=False)
    sampled_nodes = sorted(sampled_nodes)
    
    # Create mapping from old to new node indices
    node_map = {old_idx: new_idx for new_idx, old_idx in enumerate(sampled_nodes)}
    
    # Filter edges to only include sampled nodes
    mask = np.isin(edge_index[0].numpy(), sampled_nodes) & np.isin(edge_index[1].numpy(), sampled_nodes)
    sampled_edges = edge_index[:, mask]
    
    # Remap node indices
    sampled_edges = torch.tensor([[node_map[n.item()] for n in sampled_edges[0]], 
                                   [node_map[n.item()] for n in sampled_edges[1]]], dtype=torch.long)
    
    sampled_y = y[sampled_nodes]
    sampled_x = x[sampled_nodes]
    
    data = Data(x=sampled_x, edge_index=sampled_edges, y=sampled_y)
    print(f'  Sampled subgraph: {data.x.shape[0]} nodes, {data.edge_index.shape[1]} edges')

# Convert to NetworkX graph
G = to_networkx(data, to_undirected=True)

# Choose layout
print(f'\nComputing {args.layout} layout...')
if args.layout == 'spring':
    pos = nx.spring_layout(G, k=0.5, iterations=50)
elif args.layout == 'circular':
    pos = nx.circular_layout(G)
elif args.layout == 'kamada_kawai':
    pos = nx.kamada_kawai_layout(G)
elif args.layout == 'spectral':
    pos = nx.spectral_layout(G)

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left plot: Graph structure
ax = axes[0]
ax.set_title(f'{args.dataset} - Graph Structure\n{len(G.nodes())} nodes, {len(G.edges())} edges', 
             fontsize=12, fontweight='bold')
nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5, ax=ax)
nx.draw_networkx_nodes(G, pos, node_size=30, node_color='lightblue', ax=ax)
ax.axis('off')

# Right plot: Nodes colored by target value
ax = axes[1]
node_colors = data.y.numpy()
ax.set_title(f'{args.dataset} - Nodes Colored by Target Value\nMin: {node_colors.min():.2f}, Max: {node_colors.max():.2f}', 
             fontsize=12, fontweight='bold')
nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5, ax=ax)
nodes = nx.draw_networkx_nodes(G, pos, node_size=50, node_color=node_colors, 
                                cmap='viridis', ax=ax, vmin=node_colors.min(), vmax=node_colors.max())
ax.axis('off')

# Add colorbar
cbar = plt.colorbar(nodes, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('Target Value (y)', rotation=270, labelpad=20)

plt.tight_layout()

if args.save:
    print(f'Saving figure to {args.save}...')
    plt.savefig(args.save, dpi=300, bbox_inches='tight')
    print(f'Figure saved!')
else:
    print('\nDisplaying graph...')
    plt.show()

print('\nVisualization complete!')
