#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 16 17:04:28 2026

@author: sayantannagchowdhury
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# --- CONFIGURATION & AESTHETIC SETTINGS ---
plt.rcParams.update({
    'font.size': 18,
    'axes.linewidth': 2.5,
    'lines.linewidth': 3.0,
    'xtick.major.width': 2,
    'ytick.major.width': 2,
    'legend.fontsize': 14
})

Tmax, renorm_time = 7000, 1.0
S, d, sigma, C, eps = 100, 0.5, 0.8, 0.4, 2.0

styles = {
    'Predator-Prey':         {'color': 'blue',   'linestyle': '-'},
    'Competition-Mutualism': {'color': 'red',    'linestyle': '--'},
    'Random':                {'color': 'purple', 'linestyle': ':'}
}

seed_offsets = {
    "Predator-Prey": 0,
    "Competition-Mutualism": 1000,
    "Random": 2000
}

# def get_matrices(S, sigma, C, net_type):
#     mat1, mat2 = np.zeros((S, S)), np.zeros((S, S))
#     for i in range(S):
#         for j in range(i+1, S):
#             if np.random.rand() < C:
#                 g1, g2 = abs(np.random.normal(0, sigma/np.sqrt(S))), abs(np.random.normal(0, sigma/np.sqrt(S)))
#                 if net_type == 'Predator-Prey':
#                     if np.random.rand() < 0.5: mat1[i,j], mat1[j,i] = g1, -g2; mat2[i,j], mat2[j,i] = g1, -g2
#                     else: mat1[i,j], mat1[j,i] = -g1, g2; mat2[i,j], mat2[j,i] = -g1, g2
#                 elif net_type == 'Competition-Mutualism':
#                     if np.random.rand() < 0.5: mat1[i,j], mat1[j,i] = g1, g2; mat2[i,j], mat2[j,i] = g1, g2
#                     else: mat1[i,j], mat1[j,i] = -g1, -g2; mat2[i,j], mat2[j,i] = -g1, -g2
#                 else:
#                     mat1[i,j], mat1[j,i] = np.random.normal(0, sigma/np.sqrt(S)), np.random.normal(0, sigma/np.sqrt(S))
#                     mat2[i,j], mat2[j,i] = np.random.normal(0, sigma/np.sqrt(S)), np.random.normal(0, sigma/np.sqrt(S))
#     return mat1, mat2

def get_matrices(S, sigma, C, net_type):
    mat1, mat2 = np.zeros((S, S)), np.zeros((S, S))
    
    for i in range(S):
        for j in range(i+1, S):
            if np.random.rand() < C:
                
                # Generate weights for B0 (mat1)
                g1_B = abs(np.random.normal(0, sigma/np.sqrt(S)))
                g2_B = abs(np.random.normal(0, sigma/np.sqrt(S)))
                
                # Generate INDEPENDENT weights for H (mat2) to ensure H != B0
                g1_H = abs(np.random.normal(0, sigma/np.sqrt(S)))
                g2_H = abs(np.random.normal(0, sigma/np.sqrt(S)))
                
                if net_type == 'Predator-Prey':
                    # B0 assignment
                    if np.random.rand() < 0.5: mat1[i,j], mat1[j,i] = g1_B, -g2_B
                    else: mat1[i,j], mat1[j,i] = -g1_B, g2_B
                    
                    # H assignment
                    if np.random.rand() < 0.5: mat2[i,j], mat2[j,i] = g1_H, -g2_H
                    else: mat2[i,j], mat2[j,i] = -g1_H, g2_H
                        
                elif net_type == 'Competition-Mutualism':
                    # B0 assignment
                    if np.random.rand() < 0.5: mat1[i,j], mat1[j,i] = g1_B, g2_B
                    else: mat1[i,j], mat1[j,i] = -g1_B, -g2_B
                    
                    # H assignment
                    if np.random.rand() < 0.5: mat2[i,j], mat2[j,i] = g1_H, g2_H
                    else: mat2[i,j], mat2[j,i] = -g1_H, -g2_H
                        
                else: # Random
                    mat1[i,j] = np.random.normal(0, sigma/np.sqrt(S))
                    mat1[j,i] = np.random.normal(0, sigma/np.sqrt(S))
                    
                    mat2[i,j] = np.random.normal(0, sigma/np.sqrt(S))
                    mat2[j,i] = np.random.normal(0, sigma/np.sqrt(S))
                    
    return mat1, mat2

# --- WORKER FUNCTION FOR PARALLEL EXECUTION ---
def worker_realization(args):
    nt, omega, S, sigma, C, d, eps, Tmax, renorm_time, seed = args
    
    # Crucial: unique, reproducible random seed for each parallel worker
    np.random.seed(seed) 
    
    B0, H = get_matrices(S, sigma, C, nt)
    I = np.eye(S)
    
    def rhs(t, x): 
        return (-d*I + B0 + eps * np.cos(omega*t) * H) @ x
    
    x = np.random.randn(S)
    x /= np.linalg.norm(x)
    
    t = 0.0
    
    # --- 1. WARM-UP PHASE ---
    for _ in range(100):
        sol = solve_ivp(
            rhs,
            [t, t+renorm_time],
            x,
            method='RK45',
            rtol=1e-8,
            atol=1e-10
        )
        x = sol.y[:, -1]
        x /= np.linalg.norm(x)
        t += renorm_time
        
    # --- 2. MEASUREMENT PHASE ---
    growth = 0.0
    lambdas = []
    
    for step in range(1, int(Tmax/renorm_time) + 1):
        sol = solve_ivp(
            rhs, 
            [t, t+renorm_time], 
            x, 
            method='RK45',
            rtol=1e-8,
            atol=1e-10
        )
        
        x = sol.y[:, -1]
        normx = max(np.linalg.norm(x), 1e-300)
        growth += np.log(normx)
        x /= normx
        
        lambdas.append(growth / (step * renorm_time))
        t += renorm_time
        
    return lambdas

# ==========================================
# MAIN EXECUTION BLOCK
# ==========================================
if __name__ == '__main__':
    # Force 'spawn' method to ensure cross-platform consistency and clean memory
    multiprocessing.set_start_method('spawn', force=True)
    
    # --- SETUP FIGURE ---
    fig, axs = plt.subplots(1, 2, figsize=(16, 6))
    omega_values = [0.1, 0.01]
    panel_labels = ['(a)', '(b)']

    # Number of independent realizations for ensemble averaging
    n_realizations = 30

    # --- LOOP OVER OMEGAS ---
    for idx, omega in enumerate(omega_values):
        ax = axs[idx]
        print(f"\nComputing for omega = {omega}...")
        
        # Order matches manuscript
        for nt in ['Predator-Prey', 'Competition-Mutualism', 'Random']:
            print(f"  -> Parallelizing {n_realizations} realizations for {nt}...")
            
            # Prepare arguments for the worker pool (with reproducible deterministic seeds)
            tasks = [(nt, omega, S, sigma, C, d, eps, Tmax, renorm_time, 42 + seed_offsets[nt] + r) for r in range(n_realizations)]
            
            # Execute in parallel
            with ProcessPoolExecutor() as executor:
                lambda_all = list(executor.map(worker_realization, tasks))
                
            # Compute ensemble statistics
            lambda_all = np.array(lambda_all)
            mean_lambda = np.mean(lambda_all, axis=0)
            std_lambda = np.std(lambda_all, axis=0)
            
            time_array = np.arange(1, int(Tmax/renorm_time)+1) * renorm_time
            
            # Plot mean trajectory
            ax.plot(
                time_array, 
                mean_lambda, 
                label=nt, 
                color=styles[nt]['color'], 
                linestyle=styles[nt]['linestyle'],
                linewidth=3
            )
            
            # Plot standard deviation shading
            ax.fill_between(
                time_array,
                mean_lambda - std_lambda,
                mean_lambda + std_lambda,
                color=styles[nt]['color'],
                alpha=0.15
            )
        
        # --- FORMATTING EACH SUBPLOT ---
        ax.set_title(f'{panel_labels[idx]} $\omega = {omega}$', loc='left', fontweight='bold', fontsize=20)
        ax.set_xlabel(r'$t$')
        ax.grid(True, linestyle=':', alpha=0.6)
        if idx == 0:
            ax.set_ylabel(r'$\Lambda$')
            ax.legend(frameon=True, fontsize=12)

    plt.tight_layout()
    plt.savefig("Convergence_Freq_Comparison.jpeg", dpi=600, bbox_inches='tight')
    print("\nSimulation complete! Figure saved as Convergence_Freq_Comparison.jpeg")
    plt.show()