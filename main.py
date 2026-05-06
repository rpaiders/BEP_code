import numpy as np
import networkx as nx
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import math
import csv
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
Box = L
noise = 0 #by what fraction of the unit distance between nodes they are allowed to drift
PBC = True

G = Lat.Lattice_Head(L = L,
                Box = Box,
                noise = noise,
                a = a,
                en_dis=en_dis,
                PBC =PBC,
                p = 1.5,
                seed = 12345)

goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])]
hom_path, hom_time =KMC_head(G,initial = (0,0,0), goal = goal,
         seed = 12345,
         Lamda = Lamda,
         J_0 = J_0,
         a = a,
         q = q,
         F = F,
         prefac = prefac,
         denum = denum)

print(hom_path, hom_time)
print("hom done")
# def save_experiment_csv(file_name: str, x_values: np.ndarray, times: np.ndarray, x_label: str):
#     with open(file_name, mode = 'w', newline = '') as csv_file:
#         writer = csv.writer(csv_file)
#         writer.writerow(["lattice_run", x_label, "kmc_run", "time"])

#         for e in range(times.shape[0]):
#             for k in range(times.shape[1]):
#                 for n in range(times.sshape[2]):
#                     writer.writerow([e, x_values[k], n, times[e, k, n]])

# def energy_disorder_experiment(KMC_runs: int = 1000, EN_runs: int = 10, en_steps: int = 10, csv_file: str = "energy_disorder_results.csv"):
#     global L, B, F
#     F = np.array([0,0,0])
#     L = [8,8,8]
#     B = L
#     goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])]
#     #print(goal)
#     energy_scales = np.linspace(0.0, 0.19, en_steps + 1)
#     time_all_runs = np.empty((EN_runs + 1, en_steps + 1, KMC_runs), dtype=float)

#     for e in range(0, EN_runs + 1):
#         X, Y, Z, E, _ = Lat.make_lattice(L = L, noise = 0, en_dis = 1, seed = 11)
#         cords, indices = Lat.radix_storage(X,Y,Z)
#         G = Lat.graph_finalizer(cords,indices, E, B, p = 1.5)
        
#         for k in range(0, en_steps + 1):
#             en_scale = energy_scales[k]
        
#             print(f"scale {en_scale}")
#             E1 = E * en_scale
#             print(f"average {np.average(E1)}")
#             print(f"std {np.std(E1)}")
#             G = Lat.reassign_graph_energies(G, E1)
        
#             for n in range(0, KMC_runs):
#                 seed = 56785 + 4446 * n
#                 path, time = KMC_head(G,initial = (0,0,0), goal = goal,
#                             seed = seed,
#                            Lamda = Lamda,
#                             J_0 = J_0,
#                             a = a,
#                             q = q,
#                             F = F,
#                             prefac = prefac,
#                             denum = denum)
#                 time_all_runs[e, k, n] = time

#     if csv_file:
#         save_experiment_csv(csv_file, energy_scales, time_all_runs, "energy_disorder")

#     return time_all_runs, energy_scales

# def force_magnitude_experiment(KMC_runs: int = 1000, F_runs: int = 10, force_steps: int = 10, csv_file: str = "force_magnitude_results.csv"):
#     global L, B, F
#     L = [8,8,8]
#     B = L
#     goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])]
#     force_magnitudes = np.linspace(700**2 * 1E-7, 1000**2 * 1E-7, force_steps + 1)
#     force_magnitudes = np.linspace(5 * 1E-2, 10 * 1E-2, force_steps + 1)
#     time_all_runs = np.empty((F_runs + 1, force_steps + 1, KMC_runs), dtype=float)

#     for e in range(0, F_runs + 1):
#         X, Y, Z, E, _ = Lat.make_lattice(L = L, noise = 0, en_dis = 0, seed = 11 + e)
#         E = E * k
#         cords, indices = Lat.radix_storage(X,Y,Z)
#         G = Lat.graph_finalizer(cords,indices, E, B, p = 1.5)

#         for k in range(0, force_steps + 1):
#             force_mag = force_magnitudes[k]
#             F = np.array([-1.0, 0.0, 0.0]) * force_mag

#             print(f"force magnitude {force_mag}")

#             for n in range(0, KMC_runs):
#                 seed = 56785 + 4446 * n
#                 path, time = KMC_head(G,initial = (0,0,0), goal = goal,
#                             seed = seed,
#                            Lamda = Lamda,
#                             J_0 = J_0,
#                             a = a,
#                             q = q,
#                             F = F,
#                             prefac = prefac,
#                             denum = denum)
#                 time_all_runs[e, k, n] = time

#     if csv_file:
#         save_experiment_csv(csv_file, force_magnitudes, time_all_runs, "force_magnitude")

#     return time_all_runs, force_magnitudes
# region Experiment Block
# Experiment Block#########
# times_energy, scales = energy_disorder_experiment(KMC_runs = 10, EN_runs = 1, en_steps = 5)

# #Average over the lists in times and plot against energy disorder
# avg_times_energy = np.mean(times_energy, axis=(0, 2))
# sample_counts_energy = times_energy.shape[0] * times_energy.shape[2]
# std_times_energy = np.std(times_energy, axis=(0, 2), ddof=1)
# sem_times_energy = std_times_energy / np.sqrt(sample_counts_energy)

# #Keep lower error bars strictly positive so they render correctly on a log axis.
# min_positive = np.finfo(float).tiny
# lower_errors_energy = np.minimum(sem_times_energy, np.maximum(avg_times_energy - min_positive, 0.0))
# upper_errors_energy = sem_times_energy
# print(times_energy)
# print(scales)
# plt.figure()
# plt.errorbar(scales, avg_times_energy, yerr=[lower_errors_energy, upper_errors_energy], fmt='o-', capsize=4)
# plt.xlabel('Energy disorder')
# plt.ylabel('Average Time')
# plt.yscale('log')
# plt.title('Average Time vs Energy Disorder')
# plt.show()

# New force-magnitude setup + plot
# times_force, force_mags = force_magnitude_experiment(KMC_runs = 1000, F_runs = 10, force_steps = 10)


# # Average over runs to compute mobility and its SEM from time uncertainty.
# avg_times_force = np.mean(times_force, axis=(0, 2))
# print(avg_times_force[0])
# sample_counts_force = times_force.shape[0] * times_force.shape[2]
# std_times_force = np.std(times_force, axis=(0, 2), ddof=1)
# sem_times_force = std_times_force / np.sqrt(sample_counts_force)

# # Propagate SEM from time -> mobility, then convert units to cm^2/(V s).
# charge_mobilities_nm = 8 / (avg_times_force * force_mags) #in (nm^2)/Vs
# sem_charge_mobilities_nm = charge_mobilities_nm * (sem_times_force / avg_times_force)
# charge_mobilities = charge_mobilities_nm * 1E-14 #in (cm^2)/Vs
# sem_charge_mobilities = sem_charge_mobilities_nm * 1E-14

# # Keep lower errors strictly positive so error bars render on a log y-axis.
# lower_errors_charge = np.minimum(sem_charge_mobilities, np.maximum(charge_mobilities - min_positive, 0.0))
# upper_errors_charge = sem_charge_mobilities
# sqrt_force_mags = np.sqrt(force_mags)

# print(times_force)
# print(force_mags)
# plt.figure()
# plt.errorbar(sqrt_force_mags, charge_mobilities, yerr=[lower_errors_charge, upper_errors_charge], fmt='o-', capsize=4)
# plt.xlabel('Square root of force magnitude')
# plt.ylabel('Charge mobility')
# plt.yscale('log')
# plt.title('Charge Mobility vs Square Root of Force Magnitude')
# plt.show()
# endregion