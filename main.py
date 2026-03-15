import numpy as np
import networkx as nx
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import math
from mpl_toolkits.mplot3d import Axes3D
import Lattice as Lat
import AI_generated_plots_ect as AI_plots
from KMC import *

### MATERIAL CONSTANTS ###
en_dis = 0.0 #in eV typically in (0, 0.19)
Lamda = 0.23  #eV (reorganization energy, assumed to be constant between all pairs)
J_0 = 1.79e-4 #eV^2 already squared, (constant for exponential distance dependence)
k_B = 8.617333e-5 # ev/K (Boltzman constant)
planck = 6.582119569e-16 # eV*s (Plancks constant)
T = 300 # K (temperature)
a = 1 #unit distance between two nodes (nm)
q = 1 #unit charge
pi = math.pi
denum = 4*Lamda*k_B*T
prefac = np.sqrt(pi/(k_B*T*Lamda))/planck
F = np.array([-1.00,0,0]) #direction of the Field, make sure that it is of unit length to ensure correct scaling
F = F * 700**2 * 1E-7 #scaled
#
L = [8,8,8]
B = L
noise = 0 #by what fraction of the unit distance between nodes they are allowed to drift
PBC = True

G = Lat.Lattice_Head(L = L,
                B = L,
                noise = noise,
                a = a,
                en_dis=en_dis,
                PBC =PBC,
                seed = 12345)

goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])]
KMC_head(G,initial = (0,0,0), goal = goal,
         seed = 98765,
         Lamda = Lamda,
         J_0 = J_0,
         a = a,
         q = q,
         F = F,
         prefac = prefac,
         denum = denum)

def energy_disorder_experiment(KMC_runs: int = 1000, EN_runs: int = 10, en_steps: int = 10):
    global L, B, F
    F = np.array([0,0,0])
    L = [8,8,8]
    B = L
    goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])]
    print(goal)
    energy_scales = np.linspace(0.0, 0.19, en_steps + 1)
    time_all_runs = np.empty((EN_runs + 1, en_steps + 1, KMC_runs), dtype=float)

    for e in range(0, EN_runs + 1):
        X, Y, Z, E, _ = Lat.make_lattice(L = L, noise = 0, en_dis = 1, seed = 11)
        cords, indices = Lat.radix_storage(X,Y,Z)
        G = Lat.graph_finalizer(cords,indices, E, B, p = 1.5)
        
        for k in range(0, en_steps + 1):
            en_scale = energy_scales[k]
        
            print(f"scale {en_scale}")
            E1 = E * en_scale
            print(f"average {np.average(E1)}")
            print(f"std {np.std(E1)}")
            G = Lat.reassign_graph_energies(G, E1)
        
            for n in range(0, KMC_runs):
                seed = 56785 + 4446 * n
                path, time = KMC_head(G,initial = (0,0,0), goal = goal,
                            seed = seed,
                           Lamda = Lamda,
                            J_0 = J_0,
                            a = a,
                            q = q,
                            F = F,
                            prefac = prefac,
                            denum = denum)
                time_all_runs[e, k, n] = time

    return time_all_runs, energy_scales

times, scales = energy_disorder_experiment(runs = 1000, EN_runs = 10, en_steps = 10)
        
# # Average over the lists in times and plot against energy_diffs
avg_times = np.mean(times, axis=(0, 2))
print(times)
print(scales)
plt.figure()
plt.plot(scales, avg_times, 'o-')
plt.xlabel('Energy disorder')
plt.ylabel('Average Time')
plt.yscale('log')
plt.title('Average Time vs Energy Disorder')
plt.show()  
        