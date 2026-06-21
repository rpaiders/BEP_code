import numpy as np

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

def marcus_rate(G, edge, J_0, a, Lamda, q, F, prefac, denum):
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
    
def rates(G, start, J_0, a, Lamda, q, F, prefac, denum):
    # print("start")
    # print(start)
    neighbours = list(G.neighbors(start))
    nr_neigh = len(neighbours)
    #print(neighbours)
    W = np.zeros(nr_neigh)
    for ind, n in enumerate(neighbours):
        # print(n)
        W[ind] = marcus_rate(
            G,
            (start, n),
            J_0=J_0,
            a=a,
            Lamda=Lamda,
            q=q,
            F=F,
            prefac=prefac,
            denum=denum,
        )
        # print(W[ind])
        # print(G.edges[(start, n)]["vector"])

        
    return W, neighbours
             
def KMC_hom(
    G,
    J_0: float,
    a: float,
    Lamda: float,
    q: float,
    F: np.ndarray,
    prefac: float,
    denum: float,
    initial: tuple = (0,0,0),
    goal: list = [(0,0,0)],
    seed: int = 12345
):
    assert not initial in goal, "Initial node inside the goal or goal not provided"
    
    t = 0
    times = [0]
    occupied = initial
    path = [occupied]
    directions = []
    kmc_rand = np.random.default_rng(seed)#seed
    
    while (occupied not in goal):
        w, n = rates(
            G,
            occupied,
            J_0=J_0,
            a=a,
            Lamda=Lamda,
            q=q,
            F=F,
            prefac=prefac,
            denum=denum,
        )  
        #print(w)
        w_sum = np.sum(w)
        
        u1 = kmc_rand.uniform(0,1)
        #print(f"random1: {u1}")
        
        wait_time = np.log(1/u1)/w_sum
        t = t + wait_time
        
        #print(f"wait time: {wait_time}")
        #print(f"system time: {t}")
        
        u2 = kmc_rand.uniform(0,1)
        #print(f"random2: {u2}")
        #print(f"rate choices: {w}")
        w = np.cumsum(w)/w_sum
        
        n_index = np.searchsorted(w, u2)
        
        jump_direction = np.array(n[n_index]) - np.array(occupied)
        directions.append(jump_direction)
        occupied = n[n_index]
        path.append(occupied)
        times.append(t)
        # print(occupied)
      
    # print(en_dis)
    # print(w_sum)
    return path, t, times, directions

def KMC_head(G,
            Lamda: float,
            J_0: float,
            a: float,
            q: float,
            F: np.ndarray,
            prefac: float,
            denum: float,
            initial: tuple = (0,0,0),
            goal: list = [(0,0,0)],
            seed: int = 12345,
            
            ):
    """this could potentially have a function for F as a parameter that lets KMC use it
    """
    F = np.asarray(F, dtype=float)

    return KMC_hom(
        G,
        initial=initial,
        goal=goal,
        seed=seed,
        J_0=J_0,
        a=a,
        Lamda=Lamda,
        q=q,
        F=F,
        prefac=prefac,
        denum=denum,
    )