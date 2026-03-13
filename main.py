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

#
L = [8,8,8]
B = L
noise = 0 #by what fraction of the unit distance between nodes they are allowed to drift
PBC = True

G = Lat.Lattice(L = L, B = L, noise = noise, a = a, en_dis=en_dis, PBC =PBC, seed = 12345)

# (L: list = [1,1,1],
#             B: list = [1,1,1],
#             noise: float=0.0,
#             seed: int = 12345,
#             a: float = 1,
#             en_dis: float = 0.0,
#             PBC: bool = True)