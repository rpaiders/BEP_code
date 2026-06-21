import numpy as np
import networkx as nx
import scipy
import pickle
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from typing import Callable


def _preprocess_edge_task(args):
    (
        edge,
        graph,
        J_0,
        a,
        Lamda,
        q,
        F,
        prefac,
        denum,
        force,
        t_grid,
    ) = args

    rate_values = np.array(
        [
            nhom_marcus_rate(t, graph, edge, J_0, a, Lamda, q, F, prefac, denum, force)
            for t in t_grid
        ],
        dtype=float,
    )
    rate_integral_values = scipy.integrate.cumulative_trapezoid(
        rate_values,
        t_grid,
        initial=0.0,
    )
    return edge, rate_values, rate_integral_values

def _preprocess_node_task(args):
    node, outgoing_edges, graph, t_grid, indices = args

    node_rate_integral_values = np.zeros_like(t_grid, dtype=float)
    node_rate_values = np.zeros_like(t_grid, dtype=float)
    for edge in outgoing_edges:
        node_rate_integral_values += graph.edges[edge]["rate_integral_values"]
        node_rate_values += graph.edges[edge]["rate_values"]

    node_rate_integral_sparse = node_rate_integral_values[indices]
    B_spline = scipy.interpolate.make_interp_spline(t_grid[indices], node_rate_integral_sparse, k=3)

    return (
        node,
        node_rate_values,
        node_rate_integral_values,
        node_rate_integral_values[-1],
        B_spline,
    )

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
                        force: Callable[[float], np.ndarray], 
                        period: float, steps_per_period: int,
                        nr_of_interp_points: int = 28
                        ) -> nx.Graph:
    
    n_steps = steps_per_period #100 steps per period of the force, assuming that the frequency is in the order of 1E-10 Hz
    t_grid = np.linspace(0.0, period, n_steps)
    # print(t_grid)
    # print(period)
    indices = np.round(np.linspace(0, len(t_grid)-1, num=nr_of_interp_points)).astype(int)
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
        # print(t_grid.shape, rate_values.shape)
        rate_integral_values = scipy.integrate.cumulative_trapezoid(
            rate_values,
            t_grid,
            initial=0.0
        )

        G.edges[edge]["time_grid"] = t_grid
        G.edges[edge]["rate_values"] = rate_values
        G.edges[edge]["rate_integral_values"] = rate_integral_values
        G.edges[edge]["rate_integral_total"] = rate_integral_values[-1]
        # edge == ((0,0,0),(0,0,1)):
            #print(rate_integral_values[-1])
        
        
        
    for node in G.nodes:
        # Sum per-edge cumulative integrals for all outgoing edges of this node.
        outgoing_edges = list(G.out_edges(node))
        #print(len(outgoing_edges))
        node_rate_integral_values = np.zeros_like(t_grid, dtype=float)
        node_rate_values = np.zeros_like(t_grid, dtype=float)
        for edge in outgoing_edges:
            node_rate_integral_values += G.edges[edge]["rate_integral_values"]
            node_rate_values += G.edges[edge]["rate_values"]
        G.nodes[node]["time_grid"] = t_grid
        G.nodes[node]["node_rate_values"] = node_rate_values
        G.nodes[node]["node_rate_integral_values"] = node_rate_integral_values
        G.nodes[node]["rate_integral_total"] = node_rate_integral_values[-1]
        node_rate_integral_sparse = node_rate_integral_values[indices]
        #B_spline = scipy.interpolate.make_interp_spline(t_grid_sparse, node_rate_integral_sparse,k =3)
        B_spline = scipy.interpolate.PchipInterpolator(t_grid_sparse, node_rate_integral_sparse)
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
    # print(initial)
    # print(goal)
    assert not initial in goal, "Initial node inside the goal or goal not provided"
    period = 1/freq
    t = 0
    jumps = []
    jumps.append(t)
    #t2=0
    occupied = initial
    path = [occupied]
    directions = []
    kmc_rand = np.random.default_rng(seed)#seed

    while (occupied not in goal):
        
        integral_period = G.nodes[occupied]["rate_integral_total"]
        rate_value = G.nodes[occupied]["node_rate_values"][0]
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
        bin_search_2 = 1
        
        up = 2*period
        low = 0
        value = longer_spline(t_add) - integral_goal

        while  np.abs(value/integral_goal) > 1E-20: 
            t_add = (up + low)/2
            value = longer_spline(t_add) -integral_goal
            
            if value > 0:
                up = t_add
            elif value < 0:
                low = t_add
            elif value == 0:
                break
            if np.abs(up - low) < period/1E20:

                break
                
        
            
        
        
        # while np.abs(integral_goal - bin_search) > 1E-15:
            
            
            
        #     # if np.abs(bin_search - bin_search_2) < 1E-13:

        #     s = np.sign(integral_goal - bin_search)
        #     time_increase = 2 * period * g * s
        #     t_add += time_increase

        #     bin_search_2 = bin_search
        #     bin_search = longer_spline(t_add)

        #     g = g *0.5
            
        #     if (np.abs(time_increase) < 1E-100):
        #         break
            # t_add = max(0.0, min(t_add, 2 * period))
        # t_add_analytical = integral_goal / rate_value
        
        #rt = np.floor(t/period)*integral_period + spline(t % period)
        
        # print(f"wanted value {u}")
        # print(f"t_start modded correctly : {t, k*period + t_mod}")
        # print(f"make sure there is something to mod {k}")
        # print(f"calculated end time: {(k + n_u) * period + t_add}")
        # print(f"integral at t_start time: {spline(t_mod) + k* integral_period}")
        # print(f"integral at the end time: {spline(t_add) + (k+n_u) * integral_period}")
        # integral_check = spline(t_add) + (k+n_u) * integral_period-(spline(t_mod) + k* integral_period)
        # print(f"integral diference (calculated vs wanted) {integral_check - u}")
       
        
        
        t = (k + n_u) * period + t_add
        if t < 0:
            print("NEGATIVE t detected", dict(t=t, k=k, n_u=n_u, period=period, t_add=t_add, u=u, u_mod=u_mod, integral_period=integral_period, t_mod=t_mod))
        #print(f"system time: {t}")
        
        # print(u_mod)
        # print(x, u)
        # print(t, k, t_mod)
        # print(t2)
        # print(f"t end {t}")
        rt_end = np.floor(t/period)*integral_period + spline(t % period)
        # print(f"rate integral at t end {rt_end}")
        # print(f"u {u}")
        # print(f"diference in rate integral {rt_end - rt}")
        
        
        w = []
        n = list(G.neighbors(occupied))
        
        for neighbour in n:
            w.append(nhom_marcus_rate(t, G, (occupied, neighbour), J_0, a, Lamda, q, F, prefac, denum, force))
        jumps.append(t)
        u2 = kmc_rand.uniform(0,1)
        # print(f"random2: {u2}")
        # print(f"rate choices: {w}")
        w_sum = np.sum(w)
        w = np.cumsum(w)/w_sum
        n_index = np.searchsorted(w, u2)
        # determine the actual edge tuple in the graph for this jump
        next_node = n[n_index]
        if G.has_edge(occupied, next_node):
            jump_edge = (occupied, next_node)
        else:
            print("everything is falling apart go to sleep")
            jump_edge = (next_node, occupied)
        # store the edge direction vector (as provided in the graph edge attributes)
        directions.append(G.edges[jump_edge]["vector"])
        occupied = n[n_index]
        
        path.append(occupied)
        # print(occupied)

      
    if t == 0:
        print(path)
        print(t)
    return path, t, jumps, directions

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
    path, time, jumps, directions = KMC_nhom_spline(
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
    return path, time, jumps, directions