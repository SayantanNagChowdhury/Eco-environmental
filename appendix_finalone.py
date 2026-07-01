#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 14:35:33 2026

@author: sayantannagchowdhury
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

# ==========================================
# 1. SETUP & CONSTANTS
# ==========================================
S = 100
# Updated range: Starting from 10^-1 to crop out extreme low-frequency numerical artifacts
OMEGAS = np.logspace(-1, 2, 60) 
FIXED_EPS = 2.0
FIXED_C, FIXED_SIGMA, FIXED_D = 0.4, 0.8, 0.5
BASE_WARMUP = 200.0  
BASE_MEASURE = 7000.0 
I = np.eye(S)

def get_topology(net_type, S, C, sigma):
    g1 = np.random.normal(0, sigma/np.sqrt(S), (S, S))
    g2 = np.random.normal(0, sigma/np.sqrt(S), (S, S))
    B = np.zeros((S, S))
    triu_indices = np.triu_indices(S, k=1)
    coin_flips = np.random.rand(len(triu_indices[0])) < C
    idx_i = triu_indices[0][coin_flips]
    idx_j = triu_indices[1][coin_flips]
    
    if net_type == 'Random':
        B[idx_i, idx_j] = g1[idx_i, idx_j]
        B[idx_j, idx_i] = g2[idx_i, idx_j]
    elif net_type == 'Competition-Mutualism':
        B[idx_i, idx_j] = -np.abs(g1[idx_i, idx_j])
        B[idx_j, idx_i] = -np.abs(g2[idx_i, idx_j])
    elif net_type == 'Predator-Prey':
        B[idx_i, idx_j] = -np.abs(g1[idx_i, idx_j])
        B[idx_j, idx_i] = np.abs(g2[idx_i, idx_j])
    return B

def get_mle(B, H, omega, eps):
    A = B - FIXED_D * I
    rhs = lambda t, x: A @ x + (eps * np.cos(omega * t)) * (H @ x)
    
    # Exact period alignment to kill low-frequency finite-time noise
    period = 2 * np.pi / omega
    exact_warmup = np.ceil(BASE_WARMUP / period) * period
    exact_measure = np.ceil(BASE_MEASURE / period) * period
    
    x = np.random.standard_normal(S); x /= np.linalg.norm(x)
    
    # Warmup
    t = 0.0
    dt = 1.0
    while t < exact_warmup - 1e-9:
        step = min(dt, exact_warmup - t)
        sol = solve_ivp(rhs, [t, t + step], x, rtol=1e-8, atol=1e-10)
        x = sol.y[:, -1]; x /= np.linalg.norm(x); t += step
    
    # Measurement
    lyap_sum = 0.0
    while t < exact_warmup + exact_measure - 1e-9:
        step = min(dt, exact_warmup + exact_measure - t)
        sol = solve_ivp(rhs, [t, t + step], x, rtol=1e-8, atol=1e-10)
        x_new = sol.y[:, -1]
        growth = max(np.linalg.norm(x_new), 1e-300)
        lyap_sum += np.log(growth)
        x = x_new / growth; t += step
        
    return lyap_sum / exact_measure

def worker(args):
    B, H, omega, eps = args
    return get_mle(B, H, omega, eps)

# ==========================================
# 2. PARALLEL EXECUTION
# ==========================================
if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    topologies = ['Random', 'Competition-Mutualism', 'Predator-Prey']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, net_type in enumerate(topologies):
        print(f"Computing {net_type}...")
        B = get_topology(net_type, S, FIXED_C, FIXED_SIGMA)
        H_nc = get_topology(net_type, S, FIXED_C, FIXED_SIGMA)
        lambda_B = np.max(np.real(np.linalg.eigvals(B)))
        theory_comm = -FIXED_D + lambda_B
        
        tasks_c = [(B, B, w, FIXED_EPS) for w in OMEGAS]
        tasks_nc = [(B, H_nc, w, FIXED_EPS) for w in OMEGAS]
        
        with ProcessPoolExecutor() as executor:
            mle_comm = list(executor.map(worker, tasks_c))
            mle_noncomm = list(executor.map(worker, tasks_nc))
            
        print(f"Max error (H=B): {np.max(np.abs(np.array(mle_comm) - theory_comm)):.4e}")
            
        # Updated Labels
        axes[idx].axhline(theory_comm, color='k', linestyle='--', label='Analytical solution')
        axes[idx].plot(OMEGAS, mle_comm, 'b-', label='Numerical solution ($H=B$)')
        axes[idx].plot(OMEGAS, mle_noncomm, 'r-', label='Non-commutative ($H \\neq B$)')
        
        axes[idx].set_xscale('log'); axes[idx].set_title(net_type)
        axes[idx].set_xlabel(r'$\omega$'); axes[idx].set_ylabel(r'$\Lambda$')
        axes[idx].legend(frameon=False)

    plt.tight_layout(); plt.show()