from ast import Global
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
import numpy as np
#from torch import P, Graph
import time
import math
import AI_generated_plots_ect as ai_plots
import Lattice as lat

#made by AI
def graph_from_xyz(X, Y, Z):
    """
    X, Y, Z: arrays of shape (Lx, Ly, Lz)
             defining the coordinates of each lattice point
    """
    G = nx.Graph()

    Lx, Ly, Lz = X.shape

    def idx(i, j, k):
        return i * Ly * Lz + j * Lz + k

    for i in range(Lx):
        for j in range(Ly):
            for k in range(Lz):
                u = idx(i, j, k)

                # add node with 3D position
                G.add_node(
                    u,
                    pos=(X[i, j, k], Y[i, j, k], Z[i, j, k])
                )

                # nearest-neighbor edges
                if i + 1 < Lx:
                    G.add_edge(u, idx(i + 1, j, k))
                if j + 1 < Ly:
                    G.add_edge(u, idx(i, j + 1, k))
                if k + 1 < Lz:
                    G.add_edge(u, idx(i, j, k + 1))

    return G

#made by AI
def graph_from_xyz_with_edges(X, Y, Z, edges, PBC=True):
    """
    X, Y, Z : arrays of shape (Lx, Ly, Lz)
    edges   : array of shape (Lx, Ly, Lz, 3)
              giving connection ranges per site
    PBC     : periodic boundary conditions (bool)
    """
    G = nx.Graph()

    Lx, Ly, Lz = X.shape

    # 1) add all nodes
    for i in range(Lx):
        for j in range(Ly):
            for k in range(Lz):
                G.add_node(
                    (i, j, k),
                    pos=(X[i, j, k], Y[i, j, k], Z[i, j, k])
                )

    # 2) add edges using retrieve_neighbours
    for i in range(Lx):
        for j in range(Ly):
            for k in range(Lz):
                a = (i, j, k)
                neighs = retrieve_neighbours_better(a, edges, PBC)[:, 0]

                for b in neighs:
                    b = tuple(b)

                    # avoid self-loops
                    if a == b:
                        continue

                    # avoid double-adding edges
                    if not G.has_edge(a, b):
                        G.add_edge(a, b)

    return G

#made by AI 
def draw_3d_graph(G):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Extract node positions
    pos = nx.get_node_attributes(G, "pos")

    xs = [pos[n][0] for n in G.nodes()]
    ys = [pos[n][1] for n in G.nodes()]
    zs = [pos[n][2] for n in G.nodes()]

    # Draw nodes
    ax.scatter(xs, ys, zs, s=50)

    # Draw edges
    for u, v in G.edges():
        x = [pos[u][0], pos[v][0]]
        y = [pos[u][1], pos[v][1]]
        z = [pos[u][2], pos[v][2]]
        ax.plot(x, y, z)
        
        # Display vector attribute at edge midpoint
        # if 'vector' in G[u][v]:
        #     vec = G[u][v]['vector']
        #     mid_x = (pos[u][0] + pos[v][0]) / 2
        #     mid_y = (pos[u][1] + pos[v][1]) / 2
        #     mid_z = (pos[u][2] + pos[v][2]) / 2
        #     ax.text(mid_x, mid_y, mid_z, str(vec), fontsize=6)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Set equal aspect ratio
    max_range = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) / 2
    mid_x = (max(xs) + min(xs)) / 2
    mid_y = (max(ys) + min(ys)) / 2
    mid_z = (max(zs) + min(zs)) / 2
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    plt.show()
