#from turtle import pos
from ast import Global
import networkx as nx
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D 
import numpy as np
#from torch import P, Graph
import time
import math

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

### MATERIAL CONSTANTS ###
en_dis = 0.0 #typically in (0, 0.19)
Lamda = 0.23  #eV
J_0 = 1.79e-4 #already squared, eV^2
k_B = 8.617333e-5 # ev/K
planck = 6.582119569e-16 # eV*s
T = 300 # K
pi = math.pi
a = 1 #unit distance between two nodes (nm)
q = 1 #unit charge
sqrt_F = 700 #square root F

F = np.array([1,0,0]) * sqrt_F**2 #static external field (V/m)

denum = 4*Lamda*k_B*T
prefac = np.sqrt(pi/(k_B*T*Lamda))/planck


def make_lattice(L: list = [1,1,1],
                 noise: float=0.0,
                 seed: int = 12345):
    # L -size of the lattice in each dimension
    # conn_range - number of steps each nodes edges can reach in each dimension
    #assumes symetry in how far the steps go in each direction
    Lx, Ly, Lz = L
    # print(en_dis)
    # print(L)
    x = np.arange(Lx)
    y = np.arange(Ly)
    z = np.arange(Lz)
    
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    rng = np.random.default_rng(seed) #seed
    X = X + rng.uniform(-1, 1, X.shape) * noise
    Y = Y + rng.uniform(-1, 1, Y.shape) * noise
    Z = Z + rng.uniform(-1, 1, Z.shape) * noise
    E = rng.standard_normal(X.shape) * (en_dis)
   
    edges = np.full((Lx, Ly, Lz, 3), 0, dtype=np.int32)

    return X, Y, Z, E, edges

def radix_storage(X,Y,Z):
    Lx, Ly, Lz = X.shape
    N = Lx * Ly * Lz
    
    G = nx.DiGraph()
    coords = np.empty((N, 3), dtype=np.float64)
    indices = np.empty(N, dtype=object)
    idx = 0
    for i in range(Lx):
        for j in range(Ly):
            for k in range(Lz):
                coords[idx, 0] = X[i, j, k]
                coords[idx, 1] = Y[i, j, k]
                coords[idx, 2] = Z[i, j, k]
                indices[idx] = (i, j, k)
                idx += 1
    sort_order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0]))
    
    coords = coords[sort_order]
    indices = indices[sort_order]
    
    return coords, indices       
                      
def radix_find_neighbours(a, coords, indices, B, p, PBC):
    Bx, By, Bz = B
    # By = np.array([0,By,0])
    # Bz = np.array([0,0,Bz])
    
    idx = [i for i, t in enumerate(indices) if t == a][0]
    
    node_loc = coords[idx, :]
    x_val = node_loc[0]

    lower_bound = np.searchsorted(coords[:, 0], x_val - p, side='left')
    upper_bound = np.searchsorted(coords[:, 0], x_val + p, side='right')
    
    neighbours = []
    vectors = []
    #print(f"X value: {x_val}, Up: {upper_bound}, Low: {lower_bound}")
    
    offsets = np.array([[0,0,0], [0,By,0], [0,-By,0], 
                    [0,0,Bz], [0,0,-Bz], [0,By,Bz], 
                    [0,By,-Bz], [0,-By,Bz], [0,-By,-Bz]])

    for id in range(lower_bound, upper_bound):
        if id == idx:
            continue
        n_loc = coords[id, :]
        adjusted = n_loc + offsets  # shape (9, 3)
        vecs = node_loc - adjusted
        dists = np.linalg.norm(vecs, axis=1)
        min_idx = np.argmin(dists)
        if dists[min_idx] < p:
            neighbours.append(indices[id])
            vectors.append(vecs[min_idx])
        
    return neighbours, vectors

def graph_finalizer(coords: np.ndarray, 
                    indices:np.ndarray, 
                    E: np.ndarray = [],
                    B: np.ndarray = [],
                    PBC: bool = True,
                    p: float = 0) -> dict:
    G = nx.DiGraph() 
    for i, uniq in enumerate(indices):
        G.add_node(uniq, pos = coords[i], en = E[uniq[0], uniq[1], uniq[2]])
        
        
    for uniq in indices:

        neighbours, vectors = radix_find_neighbours(uniq, coords, indices,B, p, True)
        for i, n in enumerate(neighbours):
            dE = E[uniq[0], uniq[1], uniq[2]] - E[n[0], n[1], n[2]]
            v = vectors[i]
            G.add_edge(uniq, n, vector = v, dist = np.linalg.norm(v),en_dif = dE)
    return G
    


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
             
def simple_kmc(G, initial = (0,0,0), goal: list = [(0,0,0)], seed = 12345):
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

# F = np.array([0,0,0]) #static external field (V/m)
# en_dis = 0.19 
# L = [4,4,4]
# B = L
# X, Y, Z, E, _ =  make_lattice(L, noise = 0.0)
# coords, indices = radix_storage(X,Y,Z)
# G = graph_finalizer(coords, indices, E, B, True, 1.5)
#print(G.edges(indices[1]))
#print(indices[1])

# print(rates(G, (2,2,2)))

# goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])]
# print(len(goal))
# path, t = simple_kmc(G, (0,0,0), goal)
# charge_mob = L[0]/(t*sqrt_F**2)
# print(t, charge_mob, sqrt_F)


# def test_no_field(runs = 10, en_steps = 11):
#     global F, L, en_dis, B
#     F = np.array([0,0,0]) #static external field (V/m)

#     F = F * sqrt_F
#     L = [8,8,8]
#     B = L
    
    
#     energy_diss= []
#     time_all_runs = []
#     en_dis = 0.19
#     X, Y, Z, E, _ =  make_lattice(L, noise = 0.0, seed = seed2)
#     coords, indices = radix_storage(X,Y,Z)  
#     G = graph_finalizer(coords, indices, E, B, True, 1.99)
    
#     for j in range(0,en_steps+1):
#         en_dis = 0.19 *j/(en_steps)
#         E = 
    
#         energy_diss.append(en_dis)

#         seed2 = 67891 + j
#         times = []
#         for k in range(0,runs):
            
#             #print(en_dis)
#             seed2 = seed2 + k * 239400
#             goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])]
#             #print(goal)
#             path, t = simple_kmc(G, (0,0,0), goal, seed= seed2)
#             times.append(t)
            
        
#         time_all_runs.append(times)
#     return time_all_runs, energy_diss

def test_with_field(runs = 10, en_steps = 6):
    global F, L, en_dis, B
    sqrt_F = 700 #what is the issue here (0.00007)
    F = F * sqrt_F
    L = [8,8,8]
    B = L
    en_dis = 0
    

    time_all_runs = []
    F_strengths = []
    
    for j in range(0,en_steps+1):
        sqrt_F =700 +  50 *j
        F_strengths.append(sqrt_F)
        F = np.array([- 1,0,0]) #here too issue
        F = F * sqrt_F**2 * 1E-7
        times = []
        for k in range(0,runs):
            lattice_seed = 12345 + j * 10000 + k * 100
            kmc_seed = 67891 + j * 10000 + k * 100
       
            X, Y, Z, E, _ =  make_lattice(L, noise = 0.0, seed = lattice_seed)
            coords, indices = radix_storage(X,Y,Z)  
            G = graph_finalizer(coords, indices, E, B, True, 1.99)
            #print(en_dis)
            goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])]
            #print(goal)
            path, t = simple_kmc(G, (0,0,0), goal, seed= kmc_seed)
            times.append(t)
            
        
        time_all_runs.append(times)
    return time_all_runs, F_strengths

# times, energy_diffs = test_no_field(1,10)

# print(times)
# # Average over the lists in times and plot against energy_diffs
# avg_times = [np.mean(t) for t in times]
# print(avg_times)
# print(energy_diffs)
# plt.figure()
# plt.plot(energy_diffs, avg_times, 'o-')
# plt.xlabel('Energy Disorder')
# plt.ylabel('Average Time')
# plt.yscale('log')
# plt.title('Average Time vs Energy Disorder')
# plt.show()

times, F_strengths = test_with_field(1,5)

# Calculate charge mobility: μ = L / (t * F)
L_dist = 8  # lattice size in x direction (nm)
avg_times_F = [np.mean(t) for t in times]
mobilities = [L_dist / (t * F) for t, F in zip(avg_times_F, F_strengths)]

print("F_strengths:", F_strengths)
print("Mobilities:", mobilities)

plt.figure()
plt.plot(F_strengths, mobilities, 'o-')
plt.xlabel('Electric Field Strength (V/nm)')
plt.ylabel('Charge Mobility (nm²/V·s)')
plt.title('Charge Mobility vs Electric Field')
plt.show()


