#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 16:11:50 2026

@author: sayantannagchowdhury
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import concurrent.futures

# =====================================================
# PARALLEL WORKER FUNCTION
# =====================================================
def compute_lyapunov(args):
    """
    Worker function to compute the Lyapunov exponent for a specific parameter set.
    """
    sigma, d, eps, B0, H, C, omega, S, theta, Tmax, renorm_time, x0 = args

    # THEORY
    M = np.mean(np.sqrt(1 + eps**2 * np.cos(theta)**2))
    Lambda_theory = -d + sigma * np.sqrt(C) * M

    # FULL LYAPUNOV 
    # OPTIMIZATION: Matrix-vector products avoid allocating 100x100 matrices per sub-step
    def rhs(t, x):
        return -d * x + B0 @ x + (eps * np.cos(omega * t)) * (H @ x)

    x = np.copy(x0)
    x /= np.linalg.norm(x)

    # WARM-UP PHASE
    t_warmup = 0.0
    for _ in range(100):
        sol = solve_ivp(rhs, [t_warmup, t_warmup + renorm_time], x, method='RK45')
        x = sol.y[:, -1]
        x /= np.linalg.norm(x)
        t_warmup += renorm_time

    # MEASUREMENT PHASE
    measurement_time = Tmax
    growth = 0.0
    t = t_warmup
    t_final = t_warmup + measurement_time

    while t < t_final:
        sol = solve_ivp(rhs, [t, t + renorm_time], x, method='RK45')
        x = sol.y[:, -1]
        normx = np.linalg.norm(x)
        growth += np.log(normx)
        x /= normx
        t += renorm_time

    Lambda_full = growth / measurement_time

    return Lambda_theory, Lambda_full


# =====================================================
# MAIN EXECUTION
# =====================================================
if __name__ == '__main__':
    
    # PARAMETERS
    S = 100
    sigma_values = np.linspace(0.3, 1.5, 6)
    d_values = np.linspace(0.0, 1.5, 6)
    eps_values = np.linspace(0.0, 4.0, 6)
    C_values = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    omega_values = [1e-2, 1e-1, 1.0, 10.0]

    Tmax = 7000
    renorm_time = 1.0

    np.random.seed(42)
    theta = np.linspace(0, 2*np.pi, 1000)

    # STORAGE
    slope_map = np.zeros((len(C_values), len(omega_values)))
    intercept_map = np.zeros((len(C_values), len(omega_values)))
    r2_map = np.zeros((len(C_values), len(omega_values)))
    error_map = np.zeros((len(C_values), len(omega_values)))

    total_sweeps = len(C_values) * len(omega_values)
    current_sweep = 0

    print(f"\nStarting Parallel Simulation Sweep ({total_sweeps} total steps)...")

    # LOOP OVER CONNECTANCE
    for ic, C in enumerate(C_values):
        for io, omega in enumerate(omega_values):
            
            current_sweep += 1
            print(f"Processing Sweep {current_sweep}/{total_sweeps} -> C = {C}, omega = {omega} ...")
            
            tasks = []
            
            # LOOP OVER SIGMA
            for sigma in sigma_values:
                # -----------------------------------------
                # RANDOM B0
                # -----------------------------------------
                B0 = np.random.normal(0, sigma/np.sqrt(S), (S,S))
                mask_b = (np.random.rand(S,S) < C)
                B0 *= mask_b
                np.fill_diagonal(B0, 0)

                # -----------------------------------------
                # RANDOM H
                # -----------------------------------------
                H = np.random.normal(0, sigma/np.sqrt(S), (S,S))
                mask_h = (np.random.rand(S,S) < C)
                H *= mask_h
                np.fill_diagonal(H, 0)

                # PARAMETER SWEEP
                for d in d_values:
                    for eps in eps_values:
                        x0 = np.random.randn(S) 
                        tasks.append((sigma, d, eps, B0, H, C, omega, S, theta, Tmax, renorm_time, x0))

            # MULTIPROCESSING EXECUTION
            Lambda_theory_all = []
            Lambda_full_all = []
            
            # Map the tasks to all available CPU Cores
            with concurrent.futures.ProcessPoolExecutor() as executor:
                results = list(executor.map(compute_lyapunov, tasks))

            for r in results:
                Lambda_theory_all.append(r[0])
                Lambda_full_all.append(r[1])

            # FIT
            Lambda_theory_all = np.array(Lambda_theory_all)
            Lambda_full_all = np.array(Lambda_full_all)

            slope, intercept = np.polyfit(Lambda_theory_all, Lambda_full_all, 1)

            fit_line = intercept + slope * Lambda_theory_all
            ss_res = np.sum((Lambda_full_all - fit_line)**2)
            ss_tot = np.sum((Lambda_full_all - np.mean(Lambda_full_all))**2)

            if ss_tot > 0:
                r2 = 1 - ss_res/ss_tot
            else:
                r2 = np.nan

            error = np.mean(np.abs(Lambda_full_all - Lambda_theory_all))

            slope_map[ic, io] = slope
            intercept_map[ic, io] = intercept
            r2_map[ic, io] = r2
            error_map[ic, io] = error

    print("\nSimulation Complete. Saving data and plotting figures...")

    # =====================================================
    # SAVE DATA
    # =====================================================
    np.savetxt("random_slope_map.csv", slope_map, delimiter=",")
    np.savetxt("random_error_map.csv", error_map, delimiter=",")
    np.savetxt("random_intercept_map.csv", intercept_map, delimiter=",")
    np.savetxt("random_r2_map.csv", r2_map, delimiter=",")
    np.savetxt("random_C_values.csv", C_values, delimiter=",")
    np.savetxt("random_omega_values.csv", omega_values, delimiter=",")

    # =====================================================
    # PUBLICATION FIGURE (2 x 2)
    # =====================================================
    plt.rcParams.update({
        "font.size": 18,
        "axes.labelsize": 22,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18
    })

    fig, ax = plt.subplots(2, 2, figsize=(14,10))

    maps = [slope_map, intercept_map, r2_map, error_map]
    labels = ["Fit slope", "Intercept", r"$R^2$", "Mean error"]
    letters = ["(a)", "(b)", "(c)", "(d)"]
    vmins = [0.8, -0.2, 0.8, 0.0]
    vmaxs = [1.2, 0.2, 1.0, 0.4]

    for k in range(4):
        row = k // 2
        col = k % 2

        im = ax[row,col].imshow(
            maps[k],
            origin='lower',
            aspect='auto',
            cmap='viridis',
            vmin=vmins[k],
            vmax=vmaxs[k]
        )

        cbar = fig.colorbar(im, ax=ax[row,col], fraction=0.046, pad=0.04)
        cbar.set_label(labels[k])

        ax[row,col].set_xlabel(r'$\omega$')
        ax[row,col].set_ylabel(r'$C$')
        
        ax[row,col].set_xticks(np.arange(len(omega_values)))
        ax[row,col].set_xticklabels([r'$10^{-2}$', r'$10^{-1}$', r'$10^{0}$', r'$10^{1}$'])

        ax[row,col].set_yticks(np.arange(len(C_values)))
        ax[row,col].set_yticklabels([str(c) for c in C_values])

        ax[row,col].text(
            -0.15, 1.03, letters[k],
            transform=ax[row,col].transAxes,
            fontsize=20, fontweight='bold'
        )

    plt.tight_layout()
    plt.savefig("Random_Validation_2x2.pdf", bbox_inches='tight')
    plt.savefig("Random_Validation_2x2.png", dpi=600, bbox_inches='tight')
    plt.show()