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
# en_dis = 0.0 #in eV typically in (0, 0.19)
# Lamda = 0.23  #eV (reorganization energy, assumed to be constant between all pairs)
# J_0 = 1.79e-4 #eV^2 already squared, (constant for exponential distance dependence)
# k_B = 8.617333e-5 # ev/K (Boltzman constant)
# planck = 6.582119569e-16 # eV*s (Plancks constant)
# T = 300 # K (temperature)
# a = 1 #unit distance between two nodes (nm)
# q = 1 #unit charge
# pi = np.pi
# denum = 4*Lamda*k_B*T
# prefac = np.sqrt(pi/(k_B*T*Lamda))/planck
# F = np.array([-1.00,0,0])
# F = F * 700**2 * 1E-7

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
    enum = en_diff - Lamda  + q * np.inner(force(t),v) + q * np.inner(F,v)
     
    return J*prefac*np.exp((-1)*enum**2/denum)


def KMC_nhom_preprocess(G: nx.Graph,
                        J_0: float,
                        a: float,
                        Lamda: float,
                        q: float,
                        F: np.ndarray,
                        prefac: float,
                        denum: float,
                        force: Callable[[float], np.ndarray], period: float, steps_per_period: int) -> nx.Graph:
    
    n_steps = steps_per_period #100 steps per period of the force, assuming that the frequency is in the order of 1E-10 Hz
    t_grid = np.linspace(0.0, period, n_steps)
    indices = np.round(np.linspace(0, len(t_grid)-1, num=28)).astype(int)
    t_grid_sparse = t_grid[indices]
    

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
        #print(len(outgoing_edges))
        node_rate_integral_values = np.zeros_like(t_grid, dtype=float)
        for edge in outgoing_edges:
            node_rate_integral_values += G.edges[edge]["rate_integral_values"]

        G.nodes[node]["node_rate_integral_values"] = node_rate_integral_values
        G.nodes[node]["rate_integral_total"] = node_rate_integral_values[-1]
        node_rate_integral_sparse = node_rate_integral_values[indices]
        B_spline = scipy.interpolate.make_interp_spline(t_grid_sparse, node_rate_integral_sparse, k=3)
        #print(B_spline.t)
        G.nodes[node]["B_spline"] = B_spline    

    return G

def KMC_nhom_spline(G, 
                    J_0: float,
                    a: float,
                    Lamda: float,
                    q: float,
                    F: np.ndarray,
                    prefac: float,
                    denum: float,
                    initial: tuple = (0,0,0), 
                    goal: list = [(0,0,0)], 
                    freq: float = 1E10,
                    force: Callable[[float], np.ndarray] = lambda t: np.array([0,0,0]),
                    seed: int = 12345,
                    ):
    print(initial)
    print(goal)
    assert not initial in goal, "Initial node inside the goal or goal not provided"
    period = 1/freq
    t = 0
    occupied = initial
    path = [occupied]
    kmc_rand = np.random.default_rng(seed)#seed

    while (occupied not in goal):
        
        integral_period = G.nodes[occupied]["rate_integral_total"]
        spline = G.nodes[occupied]["B_spline"]
        
        def longer_spline(t):
            assert t <= 2*period
            return spline(t % period) + (t >= period) * integral_period
        
        
        k = np.floor(t / period)
        t_mod = t % period
        
        x = kmc_rand.uniform(0,1)
        u = -np.log(x)
        
        n_u = np.floor(u/integral_period)
        u_mod = u % integral_period
        
        integral_goal = u_mod + spline(t_mod)
        bin_search = 0
        t_add = 0
        g = 0.5
        # if np.isnan(integral_goal):
        #     print(u_mod)
        #     print(spline(t_mod))
        #     print(t_mod)
        #     return "debug", "debug"
        # print(f" integral_goal: {integral_goal}")
        #bin_previous = 0 #debug purpouses
        while np.abs(integral_goal - bin_search) > 1E-7:
            print(f"occupied: {occupied}")
            print(f"integral_goal: {integral_goal}")
            print(f"bin_search: {bin_search}")
            print(f"t_add: {t_add}")
            print(f"period: {period}")
            print(f"g: {g}")
            s = np.sign(integral_goal - bin_search)
            t_add += 2 * period * g * s

            # print(f"s: {s}")
            # print(f"t_add: {t_add}")
            # if np.abs(t_add) < 1E-100:
            #     return "debug", "debug"
            # bin_previous = bin_search #debug purpouses
            bin_search = longer_spline(t_add)
            # if bin_search == 0 and not bin_previous == 0:
            #     print("debug: bin_search became zero at exact evaluated t!")
            #     # Plot and inspect the exact t that produced bin_search == 0.
            #     # plot_longer_spline(
            #     #     spline,
            #     #     period,
            #     #     integral_period,
            #     #     t_add,
            #     #     t_mod,
            #     #     bin_search,
            #     #     bin_previous,
            #     # )
            #     return "debug", "debug"
            g = g *0.5
        
        # print(f"t start {t}")
        # rt = np.floor(t/period)*integral_period + spline(t % period)
        # print(f"rate integral at t {rt}")
        t = (k + n_u) * period + t_add
        # print(u_mod)
        # print(x, u)
        # print(t, k, t_mod)
        # print(f"t end {t}")
        # rt_end = np.floor(t/period)*integral_period + spline(t % period)
        # print(f"rate integral at t end {rt_end}")
        # print(f"u {u}")
        # print(f"diference in rate integral {rt_end - rt}")
        # print(integral_period)
        
        
        w = []
        n = list(G.neighbors(occupied))
        
        for neighbour in n:
            w.append(nhom_marcus_rate(t, G, (occupied, neighbour), J_0, a, Lamda, q, F, prefac, denum, force))
        
        u2 = kmc_rand.uniform(0,1)
        w_sum = np.sum(w)
        w = np.cumsum(w)/w_sum
        n_index = np.searchsorted(w, u2)
        
        occupied = n[n_index]
        path.append(occupied)
        print(occupied)

      
    
    return path, t

def nhom_KMC_head(
    G,
    Lamda: float,
    J_0: float,
    a: float,
    q: float,
    F: np.ndarray,
    prefac: float,
    denum: float,
    initial: tuple = (0,0,0),
    goal: list = [(0,0,0)],
    freq: float = 1E10,
    force: Callable[[float], np.ndarray] = lambda t: np.array([0,0,0]),
    seed: int = 12345,
    
    ):
    print("starting preprocess")
    G2 = KMC_nhom_preprocess(
        G,
        J_0=J_0,
        a=a,
        Lamda=Lamda,
        q=q,
        F=F,
        prefac=prefac,
        denum=denum,
        force=force,
        period=1 / freq,
        steps_per_period=100,
    )
    print("preprocess done")
    path, time = KMC_nhom_spline(
        G2,
        J_0=J_0,
        a=a,
        Lamda=Lamda,
        q=q,
        F=F,
        prefac=prefac,
        denum=denum,
        initial=initial,
        goal=goal,
        freq=freq,
        force=force,
        seed=seed,
    )
    return path, time