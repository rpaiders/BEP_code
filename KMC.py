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


def marcus_rate(G, edge):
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
    enum = en_diff - Lamda + q * np.inner(F,v)
     
    return J*prefac*np.exp((-1)*enum**2/denum)
    
def rates(G, start):
    # print("start")
    # print(start)
    neighbours = list(G.neighbors(start))
    nr_neigh = len(neighbours)
    #print(neighbours)
    W = np.zeros(nr_neigh)
    for ind, n in enumerate(neighbours):
        # print(n)
        W[ind] = marcus_rate(G, (start, n))
        # print(W[ind])
        # print(G.edges[(start, n)]["vector"])

        
    return W, neighbours
             
def KMC_hom(G, initial = (0,0,0), goal: list = [(0,0,0)], seed = 12345):
    assert not initial in goal, "Initial node inside the goal or goal not provided"
    
    t = 0
    occupied = initial
    path = [occupied]
    kmc_rand = np.random.default_rng(seed)#seed
    while (occupied not in goal):
        w, n = rates(G, occupied)  
        #print(w)
        w_sum = np.sum(w)
        
        u1 = kmc_rand.uniform(0,1)
        
        wait_time = np.log(1/u1)/w_sum
        t = t + wait_time
        
        u2 = kmc_rand.uniform(0,1)
        w = np.cumsum(w)/w_sum
        
        n_index = np.searchsorted(w, u2)
        
        occupied = n[n_index]
        path.append(occupied)
        print(occupied)
      
    # print(en_dis)
    # print(w_sum)
    return path, t
