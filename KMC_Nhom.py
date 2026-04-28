import numpy as np
import networkx as nx
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import scipy
import math
import csv
from mpl_toolkits.mplot3d import Axes3D
import KMC
import Lattice as Lat
import AI_generated_plots_ect as AI_plots
from KMC import *
from typing import Callable

# Default model parameters used by marcus_rate.
en_dis = 0.0 #in eV typically in (0, 0.19)
Lamda = 0.23  #eV (reorganization energy, assumed to be constant between all pairs)
J_0 = 1.79e-4 #eV^2 already squared, (constant for exponential distance dependence)
k_B = 8.617333e-5 # ev/K (Boltzman constant)
planck = 6.582119569e-16 # eV*s (Plancks constant)
T = 300 # K (temperature)
a = 1 #unit distance between two nodes (nm)
q = 1 #unit charge
pi = np.pi
denum = 4*Lamda*k_B*T
prefac = np.sqrt(pi/(k_B*T*Lamda))/planck
F = np.array([-1.00,0,0])
F = F * 700**2 * 1E-7

def nhom_marcus_rate(t, G, edge, J_0, a, Lamda, q, F, prefac, denum, force:Callable[[float], np.ndarray]):
    """ 
    edge needs to be tuple of two 3-tuples, first tuple correspondingto the start node
    
    """
    v = G.edges[edge]["vector"]
    #print(v)
    en_diff = G.edges[edge]["en_dif"]

    dist = G.edges[edge]["dist"]
    #print(dist)
    J = J_0 * np.exp((-1)* (dist-a))
    #assert np.inner(v,F) == 0.0, f"inner product nonzero {F}, {v}, {np.inner(v,F)}"
    enum = en_diff - Lamda  + q * np.inner(force(t),v) #+ q * np.inner(F,v)
     
    return J*prefac*np.exp((-1)*enum**2/denum)


def KMC_nhom_preprocess(G: nx.Graph, force: Callable[[float], np.ndarray], period: float, steps_per_period: int) -> nx.Graph:
    n_steps = steps_per_period #100 steps per period of the force, assuming that the frequency is in the order of 1E-10 Hz
    t_grid = np.linspace(0.0, period, n_steps)

    for u, v in G.edges:
        edge = (u, v)
        rate_values = np.array(
            [
                nhom_marcus_rate(t, G, edge, J_0, a, Lamda, q, F, prefac, denum, force)
                for t in t_grid
            ],
            dtype=float,
        )#nhom_marcus_rate(t, G, edge, J_0, a, Lamda, q, F, prefac, denum, force)

        rate_integral_values = scipy.integrate.cumulative_trapezoid(
            rate_values,
            t_grid,
            initial=0.0,
        )

        G.edges[edge]["time_grid"] = t_grid
        G.edges[edge]["rate_values"] = rate_values
        G.edges[edge]["rate_integral_values"] = rate_integral_values
        G.edges[edge]["rate_integral_total"] = rate_integral_values[-1]
        
        
        
    for node in G.nodes:
        # Sum per-edge cumulative integrals for all outgoing edges of this node.
        outgoing_edges = list(G.out_edges(node))
        print(len(outgoing_edges))
        node_rate_integral_values = np.zeros_like(t_grid, dtype=float)
        for edge in outgoing_edges:
            node_rate_integral_values += G.edges[edge]["rate_integral_values"]

        G.nodes[node]["node_rate_integral_values"] = node_rate_integral_values
        G.nodes[node]["rate_integral_total"] = node_rate_integral_values[-1]
        B_spline = scipy.interpolate.make_interp_spline(t_grid, node_rate_integral_values, k=3)
        G.nodes[node]["B_spline"] = B_spline
        

    return G

