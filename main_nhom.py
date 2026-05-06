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
from KMC_Nhom import *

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
freq =  1E11#Hz

def force(t: float) -> np.ndarray:
    return np.array([0,np.cos(2*pi* freq * t ),0]) * 700**2 * 1E-7 *0 

G = Lat.Lattice_Head(L = L, Box=Box, noise = noise, en_dis = en_dis, PBC = PBC, p = 1.5,seed = 12345)

#G2 = KMC_nhom_preprocess(G, force, 1/freq, 100)

nhom_path, nhom_time = nhom_KMC_head(G, initial = (0,0,0), goal = [(L[0] -1, j, k) for j in range(L[1]) for k in range(L[2])],
         freq = freq,
         force = force,
         seed = 12345,
         Lamda = Lamda,
         J_0 = J_0,
         a = a,
         q = q,
         F = F,
         prefac = prefac,
        denum = denum)
print(nhom_path, nhom_time)
print("nhom done")
# node = (1, 1, 0)
# out_e = list(G2.out_edges(node, data=True))
# #print([(u, v) for u, v, _ in out_e])
# first_edge = out_e[0][:2]
# time_grid = G2.edges[first_edge]["time_grid"]

# sum_integral = G2.nodes[node]["node_rate_integral_values"]
# spline_time_grid = np.linspace(time_grid[0], time_grid[-1], 500)
# spline_object = G2.nodes[node]["B_spline"]
# # print(spline_object.t.shape)
# # print(spline_object.c.shape)
# # print(spline_object.k)
# spline_values = np.asarray(G2.nodes[node]["B_spline"](spline_time_grid), dtype=float)
# spline_on_grid = np.asarray(G2.nodes[node]["B_spline"](time_grid), dtype=float)
# # print(spline_on_grid)

# valid_mask = np.abs(sum_integral) > 1e-12
# # print(valid_mask)
# spline_mape = float(
#     np.mean(
#         np.abs((spline_on_grid[valid_mask] - sum_integral[valid_mask]) / sum_integral[valid_mask])
#     )
#     * 100.0
# )
# # print(f"MAPE of spline fit for node {(0,1,0)}: {spline_mape}%")

# #plot the sum_integral over time
# target_edge = ((0, 1, 0), (0, 0, 0))
# if target_edge in G2.edges:
#     edge_integral = G2.edges[target_edge]["rate_values"]
# else:
#     raise ValueError("Target edge ((0,0,0),(0,3,0)) was not found in the graph.")

# fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)

# for u, v, _ in out_e:
#     axes[0].plot(
#         time_grid,
#         G2.edges[(u, v)]["rate_integral_values"],
#         linewidth=1,
#         alpha=0.35,
#         color="tab:blue",
#     )

# axes[0].plot(
#     time_grid,
#     sum_integral,
#     linewidth=4,
#     color="grey",
#     alpha=0.5,
#     label="node_rate_integral_values",
#     zorder=2,
# )
# axes[0].plot(
#     spline_time_grid,
#     spline_values,
#     linewidth=2,
#     color="tab:red",
#     linestyle=":",
#     label="node spline",
#     zorder=3,
# )
# axes[0].text(
#     0.02,
#     0.98,
#     f"MAPE: {spline_mape:.2f}%",
#     transform=axes[0].transAxes,
#     va="top",
#     ha="left",
#     bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
# )

# axes[0].set_xlabel("Time")
# axes[0].set_ylabel("Node cumulative Marcus-rate integral")
# axes[0].set_title("Node Integral and Interpolating Spline")
# axes[0].grid(True, alpha=0.3)
# axes[0].legend()

# axes[1].plot(time_grid, edge_integral, linewidth=2, color="tab:orange", label="edge integral")
# axes[1].set_xlabel("Time")
# axes[1].set_ylabel("Cumulative integral")
# axes[1].set_title("Edge Integral: ((0,1,0),(0,0,0))")
# axes[1].grid(True, alpha=0.3)

# # Overlay force(t) on the same time axis with a second y-axis.
# force_values = np.array([force(t)[1] for t in time_grid], dtype=float)
# ax1_force = axes[1].twinx()
# ax1_force.plot(time_grid, force_values, linewidth=1.8, color="tab:green", linestyle="--", label="force(t)[1]")
# ax1_force.set_ylabel("Nonhomogeneous Force component")

# lines_left, labels_left = axes[1].get_legend_handles_labels()
# lines_right, labels_right = ax1_force.get_legend_handles_labels()
# axes[1].legend(lines_left + lines_right, labels_left + labels_right, loc="best")

# plt.tight_layout()
# plt.show()


# def save_experiment_csv(file_name: str, x_values: np.ndarray, times: np.ndarray, x_label: str):
#     with open(file_name, mode = 'w', newline = '') as csv_file:
#         writer = csv.writer(csv_file)
#         writer.writerow(["lattice_run", x_label, "kmc_run", "time"])

#         for e in range(times.shape[0]):
#             for k in range(times.shape[1]):
#                 for n in range(times.shape[2]):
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
#                             Lamda = Lamda,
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
