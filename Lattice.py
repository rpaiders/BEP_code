import networkx as nx
import numpy as np

def make_lattice(L: list = [1,1,1],
                 noise: float=0.0,
                 en_dis: float = 0,
                 seed: int = 12345):
    # L -size of the lattice in each dimension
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
    
    if PBC:
        offsets = np.array([[0,0,0], [0,By,0], [0,-By,0],
                        [0,0,Bz], [0,0,-Bz], [0,By,Bz],
                        [0,By,-Bz], [0,-By,Bz], [0,-By,-Bz]])
    else:
        offsets = np.array([[0,0,0]])

    for id in range(lower_bound, upper_bound):
        if id == idx:
            continue
        n_loc = coords[id, :]
        adjusted = n_loc + offsets  # shape (9, 3)
        vecs = node_loc - adjusted
        dists = np.linalg.norm(vecs, axis=1)
        min_idx = np.argmin(dists)
        if dists[min_idx] <= p:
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
        
        neighbours, vectors = radix_find_neighbours(uniq, coords, indices,B, p, PBC)
        # if uniq == (0,0,0):
        #     print(f"nr of Neighbours of {uniq} is {len(neighbours)}")
        #     print(neighbours)
        for i, n in enumerate(neighbours):
            dE = E[uniq[0], uniq[1], uniq[2]] - E[n[0], n[1], n[2]]
            v = vectors[i]
            G.add_edge(uniq, n, vector = v, dist = np.linalg.norm(v),en_dif = dE)
    return G

def reassign_graph_energies(G: nx.DiGraph, E1: np.ndarray) -> nx.DiGraph:
    if E1.ndim != 3:
        raise ValueError("E1 must be a 3D array with shape (Lx, Ly, Lz)")

    for node in G.nodes:
        i, j, k = node
        G.nodes[node]["en"] = E1[i, j, k]

    for u, v in G.edges:
        G.edges[u, v]["en_dif"] = G.nodes[u]["en"] - G.nodes[v]["en"]

    return G
    
def Lattice_Head(L: list = [1,1,1],
            Box: list = [1,1,1],
            noise: float=0.0,
            a: float = 1,
            p: float = 1.5,
            en_dis: float = 0.0,
            PBC: bool = True,
            seed: int = 12345): #typically in (0, 0.19)):
    """
    returns a networkx DiGraph with the lattice structure.
    The nodes are indexed by their (i,j,k) coordinates in the lattice.
    Each node has attributes "pos" and "en" for position and energy respectively.
    Each edge has attributes "vector", "dist", and "en_dif" for the vector from start to end node, 
    the distance between them, and the energy difference between them respectively.
    """
    
    assert a == 1, "For now the unit distance \"a\" between molecules is always assumed to be 1"

    X, Y, Z, E, _ =  make_lattice(L, noise = noise, en_dis = en_dis, seed=seed)
    coords, indices = radix_storage(X,Y,Z)
    G = graph_finalizer(coords, indices, E, Box, PBC=PBC, p=p)
    return G

