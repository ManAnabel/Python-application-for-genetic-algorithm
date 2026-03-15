# -*- coding: utf-8 -*-
"""
Created on Fri Dec 22 15:50:11 2023
Updated with GA optimization and iterative visualization on Apr 22, 2025
@author: Stanislav
"""

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import math
from deap import base, creator, tools, algorithms
import random
from matplotlib.ticker import MaxNLocator
from pathlib import Path
import re

# === Load data ===
edges_df = pd.read_excel('Usquare_v1 Edges_info.xlsx')
nodes_df = pd.read_excel('Usquare_v1 Nodes_info.xlsx')

# === Normalize node names ===
nodes_df['Name'] = nodes_df['Name'].astype(str).str.strip().str.lower()
edges_df['From'] = edges_df['From'].astype(str).str.strip().str.lower()
edges_df['To'] = edges_df['To'].astype(str).str.strip().str.lower()

# === Create Graph ===
G = nx.Graph()

# === Add Nodes ===
for _, row in nodes_df.iterrows():
    name = row['Name']
    G.add_node(name, x=row['x'], y=row['y'], Q=row.get('Q', None), area=row.get('area', None))

# === Add Edges + Calculate Length ===
for _, row in edges_df.iterrows():
    from_node, to_node = row['From'], row['To']
    if from_node not in G.nodes or to_node not in G.nodes:
        continue

    x1, y1 = G.nodes[from_node]['x'], G.nodes[from_node]['y']
    x2, y2 = G.nodes[to_node]['x'], G.nodes[to_node]['y']
    length = math.hypot(x2 - x1, y2 - y1)
    G.add_edge(from_node, to_node, weight=length)

# === GA Setup ===
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))  # Minimizing cost
creator.create("Individual", list, fitness=creator.FitnessMin)

def random_config():
    return [random.randint(0, 1) for _ in range(G.number_of_edges())]

def evaluate(individual):
    total_cost = 0
    edge_list = list(G.edges())
    subgraph = nx.Graph()
    subgraph.add_nodes_from(G.nodes(data=True))
    active_edges = []
    transported_energy = 0

    for include, edge in zip(individual, edge_list):
        if include:
            subgraph.add_edge(*edge, **G.edges[edge])
            total_cost += G.edges[edge]['weight']
            active_edges.append(edge)
            # Assuming transported energy is proportional to the number of active edges for simplicity
            transported_energy += 1

    # Check if the subgraph is connected
    if not nx.is_connected(subgraph):
        total_cost += 1e9  # Increased penalty for disconnected network

    # Constraint: Ensure at least 70% of nodes are connected
    connected_nodes = len(list(nx.connected_components(subgraph))[0]) if subgraph.nodes() else 0
    total_nodes = len(G.nodes)
    connected_percentage = connected_nodes / total_nodes

    if connected_percentage < 0.1:
        # Apply a penalty for not having at least 70% of the nodes connected
        total_cost += 1e6 * (0.7 - connected_percentage)  # Large penalty for violating the constraint

    return (total_cost,)

toolbox = base.Toolbox()
toolbox.register("individual", tools.initIterate, creator.Individual, random_config)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", evaluate)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
toolbox.register("select", tools.selTournament, tournsize=3)

# === GA with Iterative Visualization and Indicator Tracking ===
def run_ga_with_visualization_and_indicators(generations=0.05, pop_size=1):  # Reduced for demonstration
    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", np.min)

    edge_list = list(G.edges())
    pos_initial = {node: (G.nodes[node]['x'], G.nodes[node]['y']) for node in G.nodes}

    connected_nodes_history = []
    total_length_history = []
    transported_energy_history = []

    for gen in range(generations):
        # Evaluate the entire population
        fitnesses = list(map(toolbox.evaluate, pop))
        for ind, fit in zip(pop, fitnesses):
            ind.fitness.values = fit

        # Select the next generation
        offspring = algorithms.varAnd(pop, toolbox, cxpb=0.7, mutpb=0.2)

        # Evaluate the offspring
        fitnesses_offspring = list(map(toolbox.evaluate, offspring))
        for ind, fit in zip(offspring, fitnesses_offspring):
            ind.fitness.values = fit

        # Update the hall of fame with the generated individuals
        hof.update(offspring)

        # Replace the current population by the offspring
        pop[:] = toolbox.select(offspring, k=len(pop))

        # --- Visualization for the best individual of the current generation ---
        best_ind_current_gen = tools.selBest(pop, k=1)[0]
        active_edges_current_gen = [edge for include, edge in zip(best_ind_current_gen, edge_list) if include]
        subgraph_current_gen = nx.Graph()
        subgraph_current_gen.add_nodes_from(G.nodes())
        subgraph_current_gen.add_edges_from(active_edges_current_gen)

        connected_nodes = len(list(nx.connected_components(subgraph_current_gen))[0]) if subgraph_current_gen.nodes() else 0
        total_length_current_gen = sum(G.edges[edge]['weight'] for edge in active_edges_current_gen)
        transported_energy_current_gen = len(active_edges_current_gen) # Simple proxy

        connected_nodes_history.append(connected_nodes)
        total_length_history.append(total_length_current_gen)
        transported_energy_history.append(transported_energy_current_gen)

        plt.figure(figsize=(8, 6))
        nx.draw(G, pos_initial, labels={}, node_size=300, node_color='lightgray', width=10, alpha=1)
        nx.draw_networkx_edges(G, pos_initial, edgelist=active_edges_current_gen, edge_color='orange', width=10, alpha=1)
        nx.draw_networkx_nodes(G, pos_initial, nodelist=G.nodes(), node_size=300, node_color='lightgray', alpha=1)
        nx.draw_networkx_labels(G, pos_initial, labels={n: n for n in G.nodes()}, font_size=7, font_weight='bold')
        plt.title(f"Generation {gen+1} Best Individual\nConnected Nodes: {connected_nodes}, Total Length: {total_length_current_gen:.2f}, Transported Energy: {transported_energy_current_gen}", fontsize=10)
        plt.axis('off')
        title_text = plt.title(f"Generation {gen+1} Best Individual\nConnected Nodes: {connected_nodes}, Total Length: {total_length_current_gen:.2f}, Transported Energy: {transported_energy_current_gen}", fontsize=10)
        plot_title = title_text.get_text()
        safe_title = re.sub(r'[\\/*?:"<>|\n]', "_", plot_title)
        filename = safe_title.replace(" ", "_") + ".tiff"
        folder_path = Path(r"C:\Users\Stanislav\Vrije Universiteit Brussel\OPTIMESH-VUB - Documents\Stas thesis\diagrams")
        full_path = folder_path / filename
        plt.savefig(full_path, format="tiff", dpi=300)
        plt.show()

    return hof[0], connected_nodes_history, total_length_history, transported_energy_history

# === Run GA with Iterative Visualization and Indicator Tracking ===
best_ind_final, connected_history, length_history, transported_energy_history = run_ga_with_visualization_and_indicators(generations=100)  # Increased generations

# === Visualization of Indicator Trends ===
plt.figure(figsize=(15, 5))

# First subplot: Connected Buildings
plt.subplot(1, 3, 1)
plt.plot(range(1, len(connected_history) + 1), connected_history, marker='o')
plt.xlabel("Generation")
plt.ylabel("Number of Connected Buildings")
ax1 = plt.gca()  # Get the current axes object for the first subplot
ax1.yaxis.set_major_locator(MaxNLocator(integer=True))
plt.title("Connected Buildings")
plt.grid(True)

# Second subplot: Total Length
plt.subplot(1, 3, 2)
plt.plot(range(1, len(length_history) + 1), length_history, marker='o')
plt.xlabel("Generation")
plt.ylabel("Total Length [m]")
plt.title("Total Length [m]")
plt.grid(True)

# Third subplot: Transported Energy
plt.subplot(1, 3, 3)
plt.plot(range(1, len(transported_energy_history) + 1), transported_energy_history, marker='o')
plt.xlabel("Generation")
plt.ylabel("Transported Energy [GWh]")
plt.title("Transported Energy [GWh]")
plt.grid(True)

title_text = plt.title("Transported Energy [GWh]", fontsize=12)
plot_title = title_text.get_text()
filename = plot_title.replace(" ", "_").replace(":", "").replace("/", "-") + ".tiff"
folder_path = Path(r"C:\Users\Stanislav\Vrije Universiteit Brussel\OPTIMESH-VUB - Documents\Stas thesis\diagrams")
full_path = folder_path / filename
plt.savefig(full_path, format="tiff", dpi=300)

plt.show()

# === Visualization of Final Optimized Network ===
edge_list_optimized = list(G.edges())
optimized_edges = [edge for include, edge in zip(best_ind_final, edge_list_optimized) if include]

# Ensure the optimized graph is connected for final visualization
optimized_graph = nx.Graph()
optimized_graph.add_nodes_from(G.nodes(data=True))
optimized_graph.add_edges_from(optimized_edges)

if not nx.is_connected(optimized_graph):
    mst_edges = list(nx.minimum_spanning_tree(G).edges())
    optimized_edges.extend([edge for edge in mst_edges if edge not in optimized_edges and (edge[1], edge[0]) not in optimized_edges])

plt.figure(figsize=(8, 6))
pos_initial = {node: (G.nodes[node]['x'], G.nodes[node]['y']) for node in G.nodes}
nx.draw(G, pos_initial, labels={}, node_size=300, node_color='lightgreen', edge_color='lightgray', width=10, alpha=1)
nx.draw_networkx_edges(G, pos_initial, edgelist=optimized_edges, edge_color='red', width=10, alpha=1)
nx.draw_networkx_nodes(G, pos_initial, nodelist=G.nodes(), node_size=300, node_color='lightgreen', alpha=1)
nx.draw_networkx_labels(G, pos_initial, labels={n: n for n in G.nodes()}, font_size=7, font_weight='bold')
plt.title("Final Optimized Network (GA)", fontsize=12)
plt.axis('off')

title_text = plt.title("Final Optimized Network (GA)", fontsize=12)
plot_title = title_text.get_text()
filename = plot_title.replace(" ", "_").replace(":", "").replace("/", "-") + ".tiff"
folder_path = Path(r"C:\Users\Stanislav\Vrije Universiteit Brussel\OPTIMESH-VUB - Documents\Stas thesis\diagrams")
full_path = folder_path / filename
plt.savefig(full_path, format="tiff", dpi=300)

plt.show()