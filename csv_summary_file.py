import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


#import the csv file 
df_800 = pd.read_csv("energy_disorder_results_redo_hom_800_energy_10-20.csv")
df_0 = pd.read_csv("energy_disorder_results_redo_hom_0_energy_10-20.csv")

#now i need to turn the csv into an np array

# Make sure expected columns exist and are clean
df_800.columns = df_800.columns.str.strip()

# Convert index columns to int and value column to float
df_800["lattice_run"] = df_800["lattice_run"].astype(int)
df_800["energy_disorder"] = df_800["energy_disorder"].astype(float)
df_800["kmc_run"] = df_800["kmc_run"].astype(int)
df_800["time"] = pd.to_numeric(df_800["time"], errors="coerce")

# Keep only the first ten lattice resamples (drop lattice_run >= 10)
#df_800 = df_800[df_800["lattice_run"] < 10].copy()
# print("df_800 rows after keeping first 10 lattice runs:", len(df_800))

# Build array shape from max index in each dimension
n_lattice = int(df_800["lattice_run"].max()) + 1
n_energy = 3
n_kmc = int(df_800["kmc_run"].max()) + 1

# Fill with NaN for missing combinations
time_array = np.full((n_lattice, n_energy, n_kmc), np.nan, dtype=float)

# Place time values at [lattice_run, energy_disorder, kmc_run]
time_array[
	df_800["lattice_run"].to_numpy(),
	(df_800["energy_disorder"].to_numpy()/0.095).astype(int),
	df_800["kmc_run"].to_numpy(),
] = df_800["time"].to_numpy()
kmc_avg = np.nanmean(time_array, axis=2)
lattice_avg = np.nanmean(kmc_avg, axis=0)

# Plot lattice averages with error bars (std across lattice runs)
energy_vals = np.arange(n_energy) * 0.095

print("lattice energy disorder averages:", lattice_avg)

# Compute standard deviation and standard error (SEM) across lattice runs for each energy
lattice_stds = np.nanstd(kmc_avg, axis=0)
counts = np.sum(~np.isnan(kmc_avg), axis=0)
with np.errstate(divide='ignore', invalid='ignore'):
	lattice_sems = lattice_stds / np.sqrt(counts)
	lattice_sems[counts == 0] = np.nan

print("lattice_stds:", lattice_stds)
print("lattice_sems:", lattice_sems)

# Repeat the same processing for df_0
df_0.columns = df_0.columns.str.strip()

df_0["lattice_run"] = df_0["lattice_run"].astype(int)
df_0["energy_disorder"] = df_0["energy_disorder"].astype(float)
df_0["kmc_run"] = df_0["kmc_run"].astype(int)
df_0["time"] = pd.to_numeric(df_0["time"], errors="coerce")

n_lattice_0 = int(df_0["lattice_run"].max()) + 1
energy_vals_0 = np.sort(df_0["energy_disorder"].dropna().astype(float).unique())
n_energy_0 = len(energy_vals_0)
n_kmc_0 = int(df_0["kmc_run"].max()) + 1

time_array_0 = np.full((n_lattice_0, n_energy_0, n_kmc_0), np.nan, dtype=float)
energy_to_index_0 = {value: index for index, value in enumerate(energy_vals_0)}
energy_index_0 = df_0["energy_disorder"].map(energy_to_index_0).to_numpy()

time_array_0[
	df_0["lattice_run"].to_numpy(),
	energy_index_0,
	df_0["kmc_run"].to_numpy(),
] = df_0["time"].to_numpy()

kmc_avg_0 = np.nanmean(time_array_0, axis=2)
lattice_avg_0 = np.nanmean(kmc_avg_0, axis=0)

print("df_0 lattice energy averages:", lattice_avg_0)

lattice_stds_0 = np.nanstd(kmc_avg_0, axis=0)
counts_0 = np.sum(~np.isnan(kmc_avg_0), axis=0)
with np.errstate(divide='ignore', invalid='ignore'):
	lattice_sems_0 = lattice_stds_0 / np.sqrt(counts_0)
	lattice_sems_0[counts_0 == 0] = np.nan

print("df_0 lattice_stds:", lattice_stds_0)
print("df_0 lattice_sems:", lattice_sems_0)

# Combined plot for df_800 and df_0 in the same figure
plt.figure(figsize=(7, 4.5))

plt.errorbar(
	energy_vals,
	lattice_avg,
	yerr=lattice_sems,
	fmt='o',
	linestyle='--',
	color='C0',
	alpha=0.35,
	capsize=4,
	elinewidth=1.0,
	label=r'$|F_{\mathrm{nhom}}| = 800$',
	zorder=2,
)
plt.scatter(energy_vals, lattice_avg, color='C0', edgecolor='black', zorder=3)

plt.errorbar(
	energy_vals_0,
	lattice_avg_0,
	yerr=lattice_sems_0,
	fmt='o',
	linestyle='--',
	color='C1',
	alpha=0.35,
	capsize=4,
	elinewidth=1.0,
	label=r'$|F_{\mathrm{nhom}}| = 0$',
	zorder=2,
)
plt.scatter(energy_vals_0, lattice_avg_0, color='C1', edgecolor='black', zorder=3)

plt.xlabel(r'Energy disorder $\sigma$ [eV]')
plt.ylabel(r'Time of flight $\tau$ [s]')
plt.title(r'ToF dependence on energy disorder for $|F_{\mathrm{nhom}}| = 800$ and  $|F_{\mathrm{nhom}}| = 0$')
plt.grid(False)
plt.yscale('log')
plt.xticks(np.unique(np.concatenate([energy_vals, energy_vals_0])), [f"{v:.3f}" for v in np.unique(np.concatenate([energy_vals, energy_vals_0]))])
6
# (minor y-ticks removed per user request)
plt.legend()
plt.tight_layout()
plt.savefig('combined_lattice_avg_with_sem.png', dpi=150)
plt.show()
