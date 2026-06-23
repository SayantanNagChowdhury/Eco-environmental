#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 17 17:57:15 2026

@author: sayantannagchowdhury
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import concurrent.futures
import os

# Failsafe for the progress bar
try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

# ======================================================================
# GLOBAL CONFIGURATION
# ======================================================================
N_POINTS = 50          # Resolution of the phase diagram grids (50x50)
TMAX = 7000            # Measurement time
WARMUP_STEPS = 100     # Transient steps to discard
RENORM_TIME = 1.0      # Time between vector renormalizations
S = 100                # Number of species

# Fixed Parameters for the cross-sections
FIXED_OMEGA = 0.01
FIXED_EPS = 2.0
FIXED_C = 0.4
FIXED_SIGMA = 0.8
FIXED_D = 0.5

# ======================================================================
# BASE MATRIX GENERATOR (Ensures smooth topological phase boundaries)
# ======================================================================
def get_base_matrices(S, seed=42):
    np.random.seed(seed)
    base_g_B = np.random.normal(0, 1/np.sqrt(S), (S,S))
    base_g_H = np.random.normal(0, 1/np.sqrt(S), (S,S))
    base_r_B = np.random.rand(S,S)
    base_r_H = np.random.rand(S,S)
    base_coin_B = np.random.rand(S,S)
    base_coin_H = np.random.rand(S,S)
    return base_g_B, base_g_H, base_r_B, base_r_H, base_coin_B, base_coin_H

# ======================================================================
# PARALLEL WORKER FUNCTION
# ======================================================================
def compute_point(args):
    panel, i, j, net_type, S, C, sigma, eps, d, omega, Tmax, renorm_time, warmup_steps = args

    # Deterministic generation ensures smooth scaling across the phase diagram
    base_g_B, base_g_H, base_r_B, base_r_H, base_coin_B, base_coin_H = get_base_matrices(S, seed=42)

    # 1. BUILD MATRICES NATIVELY
    if net_type == 'Random':
        B0 = base_g_B * sigma * (base_r_B < C)
        np.fill_diagonal(B0, 0)
        H = base_g_H * sigma * (base_r_H < C)
        np.fill_diagonal(H, 0)
    else:
        B0 = np.zeros((S,S)); H = np.zeros((S,S))
        for r_idx in range(S):
            for c_idx in range(r_idx+1, S):
                # B0 Matrix
                if base_r_B[r_idx, c_idx] < C:
                    g1 = abs(base_g_B[r_idx, c_idx] * sigma)
                    g2 = abs(base_g_B[c_idx, r_idx] * sigma)
                    if base_coin_B[r_idx, c_idx] < 0.5:
                        if net_type == 'Competition-Mutualism': B0[r_idx, c_idx], B0[c_idx, r_idx] = g1, g2
                        else: B0[r_idx, c_idx], B0[c_idx, r_idx] = -g1, g2  # Predator-Prey
                    else:
                        if net_type == 'Competition-Mutualism': B0[r_idx, c_idx], B0[c_idx, r_idx] = -g1, -g2
                        else: B0[r_idx, c_idx], B0[c_idx, r_idx] = g1, -g2
                
                # H Matrix
                if base_r_H[r_idx, c_idx] < C:
                    h1 = abs(base_g_H[r_idx, c_idx] * sigma)
                    h2 = abs(base_g_H[c_idx, r_idx] * sigma)
                    if base_coin_H[r_idx, c_idx] < 0.5:
                        if net_type == 'Competition-Mutualism': H[r_idx, c_idx], H[c_idx, r_idx] = h1, h2
                        else: H[r_idx, c_idx], H[c_idx, r_idx] = -h1, h2
                    else:
                        if net_type == 'Competition-Mutualism': H[r_idx, c_idx], H[c_idx, r_idx] = -h1, -h2
                        else: H[r_idx, c_idx], H[c_idx, r_idx] = h1, -h2

    # 2. CALCULATE THEORY
    theta_arr = np.linspace(0, 2*np.pi, 1000)
    M = np.mean(np.sqrt(1 + eps**2 * np.cos(theta_arr)**2))
    
    if net_type == 'Random': K = 1.0
    elif net_type == 'Competition-Mutualism': K = 1.0 + 2.0/np.pi
    elif net_type == 'Predator-Prey': K = 1.0 - 2.0/np.pi
    
    Lambda_theory = -d + sigma * np.sqrt(C) * K * M

    # 3. CALCULATE NUMERICAL LYAPUNOV
    def rhs(t, x):
        return -d * x + B0 @ x + (eps * np.cos(omega * t)) * (H @ x)

    np.random.seed(43) # Lock initial state for smoothness
    x = np.random.randn(S)
    x /= np.linalg.norm(x)

    t_warmup = 0.0
    for _ in range(warmup_steps): # Transient phase
        sol = solve_ivp(rhs, [t_warmup, t_warmup + renorm_time], x, method='RK45')
        x = sol.y[:, -1]
        x /= np.linalg.norm(x)
        t_warmup += renorm_time

    growth = 0.0
    t = t_warmup
    t_final = t_warmup + Tmax
    while t < t_final:
        sol = solve_ivp(rhs, [t, t + renorm_time], x, method='RK45')
        x = sol.y[:, -1]
        normx = np.linalg.norm(x)
        growth += np.log(normx)
        x /= normx
        t += renorm_time

    Lambda_full = growth / Tmax

    return (panel, i, j, Lambda_full, Lambda_theory)

# ======================================================================
# MAIN EXECUTION
# ======================================================================
if __name__ == '__main__':
    
    print("=========================================================")
    print(f" PHASE DIAGRAM GENERATOR ({N_POINTS}x{N_POINTS} Resolution)")
    print("=========================================================")
    if not HAS_TQDM:
        print(" Notice: 'tqdm' is not installed. Progress will be silent.")
        print(" We recommend opening your Task Manager to verify CPU usage.")
    print("=========================================================\n")

    # The 4 Grids
    omega_arr = np.logspace(-2, 1, N_POINTS)
    C_arr = np.linspace(0.1, 1.0, N_POINTS)
    eps_arr = np.linspace(0.0, 4.0, N_POINTS)
    sigma_arr = np.linspace(0.1, 2.0, N_POINTS)
    d_arr = np.linspace(0.0, 2.0, N_POINTS)

    network_types = ['Random', 'Competition-Mutualism', 'Predator-Prey']

    # LOOP OVER NETWORKS
    for net_type in network_types:
        print(f"\n---> Commencing Parallel Sweep for: {net_type.upper()}")

        tasks = []
        
        # Build tasks for all 4 panels
        # Panel a: C varies
        for i, y_val in enumerate(C_arr):
            for j, x_val in enumerate(omega_arr):
                tasks.append(('a', i, j, net_type, S, y_val, FIXED_SIGMA, FIXED_EPS, FIXED_D, x_val, TMAX, RENORM_TIME, WARMUP_STEPS))
        # Panel b: eps varies
        for i, y_val in enumerate(eps_arr):
            for j, x_val in enumerate(omega_arr):
                tasks.append(('b', i, j, net_type, S, FIXED_C, FIXED_SIGMA, y_val, FIXED_D, x_val, TMAX, RENORM_TIME, WARMUP_STEPS))
        # Panel c: sigma varies
        for i, y_val in enumerate(sigma_arr):
            for j, x_val in enumerate(omega_arr):
                tasks.append(('c', i, j, net_type, S, FIXED_C, y_val, FIXED_EPS, FIXED_D, x_val, TMAX, RENORM_TIME, WARMUP_STEPS))
        # Panel d: d varies
        for i, y_val in enumerate(d_arr):
            for j, x_val in enumerate(omega_arr):
                tasks.append(('d', i, j, net_type, S, FIXED_C, FIXED_SIGMA, FIXED_EPS, y_val, x_val, TMAX, RENORM_TIME, WARMUP_STEPS))

        # Storage Arrays
        Z_num_dict = {p: np.zeros((N_POINTS, N_POINTS)) for p in ['a', 'b', 'c', 'd']}
        Z_theory_dict = {p: np.zeros((N_POINTS, N_POINTS)) for p in ['a', 'b', 'c', 'd']}

        # Execute Parallel Mapping
        with concurrent.futures.ProcessPoolExecutor() as executor:
            if HAS_TQDM:
                results = list(tqdm(executor.map(compute_point, tasks), total=len(tasks), desc="Grid Progress"))
            else:
                results = list(executor.map(compute_point, tasks))

        # Unpack Results
        for r in results:
            panel, i, j, L_num, L_th = r
            Z_num_dict[panel][i, j] = L_num
            Z_theory_dict[panel][i, j] = L_th

        # SAVE RAW DATA (CSVs)
        safe_name = net_type.replace('-', '')
        for p in ['a', 'b', 'c', 'd']:
            np.savetxt(f"{safe_name}_Panel_{p}_Num.csv", Z_num_dict[p], delimiter=",")
            np.savetxt(f"{safe_name}_Panel_{p}_Theory.csv", Z_theory_dict[p], delimiter=",")

        print(f"Data saved. Plotting phase diagrams for {net_type}...")

        # PLOTTING
        plt.rcParams.update({"font.size": 18, "axes.labelsize": 22})
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        ax = axes.flatten()

        panels = ['a', 'b', 'c', 'd']
        y_labels = [r'$C$', r'$\epsilon$', r'$\sigma$', r'$d$']
        y_arrays = [C_arr, eps_arr, sigma_arr, d_arr]

        for idx, panel in enumerate(panels):
            X, Y = np.meshgrid(omega_arr, y_arrays[idx])
            Z = Z_num_dict[panel]
            Z_th = Z_theory_dict[panel]

            # Enforce symmetrical color mapping around 0.0 (White = 0, Red = Unstable, Blue = Stable)
            vmax = max(abs(np.nanmin(Z)), abs(np.nanmax(Z)))
            if vmax == 0: vmax = 1.0 # Fallback 
            
            # Contour Map
            cf = ax[idx].contourf(X, Y, Z, levels=100, cmap='coolwarm', vmin=-vmax, vmax=vmax)

            # Numerical Stability Boundary (Black Solid Line)
            if np.nanmin(Z) <= 0.0 and np.nanmax(Z) >= 0.0:
                ax[idx].contour(X, Y, Z, levels=[0.0], colors='black', linewidths=2.5)

            # Theoretical Stability Boundary (Neon Green Dashed Line)
            if np.nanmin(Z_th) <= 0.0 and np.nanmax(Z_th) >= 0.0:
                ax[idx].contour(X, Y, Z_th, levels=[0.0], colors='lime', linestyles='dashed', linewidths=2.5)

            cbar = fig.colorbar(cf, ax=ax[idx], pad=0.02)
            cbar.set_label(r'$\Lambda$')

            ax[idx].set_xscale('log')
            ax[idx].set_xlabel(r'$\omega$')
            ax[idx].set_ylabel(y_labels[idx])
            ax[idx].text(-0.15, 1.05, f"({panel})", transform=ax[idx].transAxes, fontsize=20, fontweight='bold')

        plt.suptitle(f"Stability Phase Diagrams: {net_type}", fontweight='bold', fontsize=24)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(f"{safe_name}_PhaseDiagram.jpeg", dpi=600, bbox_inches='tight')
        plt.close()

    print("\nALL TASKS COMPLETE. Check your directory for the JPEGs and CSVs!")