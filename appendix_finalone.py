#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  1 14:35:33 2026

@author: sayantannagchowdhury
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os

# ==========================================
# 0. PUBLICATION READY FORMATTING
# ==========================================
plt.rcParams.update({
    'font.size': 18,             
    'axes.labelsize': 24,        
    'axes.titlesize': 24,        
    'xtick.labelsize': 20,       
    'ytick.labelsize': 20,       
    'legend.fontsize': 20,       
    'axes.linewidth': 2.5,       
    'lines.linewidth': 3.5,      
    'xtick.major.width': 2.5,    
    'ytick.major.width': 2.5,    
    'xtick.major.size': 10.0,     
    'ytick.major.size': 10.0,     
    'xtick.minor.width': 1.5,
    'ytick.minor.width': 1.5,
    'xtick.minor.size': 6.0,
    'ytick.minor.size': 6.0,
})

# ==========================================
# 1. SETUP & CONSTANTS
# ==========================================
S = 100
OMEGAS = np.logspace(-1, 2, 60) 
FIXED_EPS = 2.0
FIXED_C, FIXED_SIGMA, FIXED_D = 0.4, 0.8, 0.5
BASE_WARMUP = 200.0  
BASE_MEASURE = 7000.0 
I = np.eye(S)

# Toggles whether to force a re-computation even if data exists
FORCE_RECOMPUTE = False 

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
    
    period = 2 * np.pi / omega
    exact_warmup = np.ceil(BASE_WARMUP / period) * period
    exact_measure = np.ceil(BASE_MEASURE / period) * period
    
    x = np.random.standard_normal(S); x /= np.linalg.norm(x)
    
    t = 0.0
    dt = 1.0
    while t < exact_warmup - 1e-9:
        step = min(dt, exact_warmup - t)
        sol = solve_ivp(rhs, [t, t + step], x, rtol=1e-8, atol=1e-10)
        x = sol.y[:, -1]; x /= np.linalg.norm(x); t += step
    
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
# 2. DATA MANAGEMENT & PLOTTING
# ==========================================
if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    topologies = ['Random', 'Competition-Mutualism', 'Predator-Prey']
    panel_labels = ['(a)', '(b)', '(c)']
    
    # Made figure slightly taller to accommodate the unified legend
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    
    for idx, net_type in enumerate(topologies):
        filename = f"mle_data_{net_type.replace('-', '_')}.npz"
        
        # --- 1. CHECK FOR CACHED DATA ---
        if os.path.exists(filename) and not FORCE_RECOMPUTE:
            print(f"Loading existing data for {net_type} from {filename}...")
            data = np.load(filename)
            omegas_plot = data['omegas']
            mle_comm = data['mle_comm']
            mle_noncomm = data['mle_noncomm']
            theory_comm = data['theory_comm']
            
        # --- 2. COMPUTE IF NO DATA EXISTS ---
        else:
            print(f"Computing {net_type} (This will take a moment)...")
            B = get_topology(net_type, S, FIXED_C, FIXED_SIGMA)
            H_nc = get_topology(net_type, S, FIXED_C, FIXED_SIGMA)
            lambda_B = np.max(np.real(np.linalg.eigvals(B)))
            theory_comm = -FIXED_D + lambda_B
            
            tasks_c = [(B, B, w, FIXED_EPS) for w in OMEGAS]
            tasks_nc = [(B, H_nc, w, FIXED_EPS) for w in OMEGAS]
            
            with ProcessPoolExecutor() as executor:
                mle_comm = list(executor.map(worker, tasks_c))
                mle_noncomm = list(executor.map(worker, tasks_nc))
                
            # Save the computed data to a file
            np.savez(filename, omegas=OMEGAS, mle_comm=mle_comm, 
                     mle_noncomm=mle_noncomm, theory_comm=theory_comm)
            omegas_plot = OMEGAS
            
        # --- 3. PLOTTING ---
        axes[idx].axhline(theory_comm, color='k', linestyle='--', label='Analytical solution')
        axes[idx].plot(omegas_plot, mle_comm, 'b-', label='Numerical solution ($H=B$)')
        axes[idx].plot(omegas_plot, mle_noncomm, 'r-', label='Non-commutative ($H \\neq B$)')
        
        axes[idx].set_xscale('log')
        axes[idx].set_title(net_type, pad=15)
        axes[idx].set_xlabel(r'$\omega$')
        axes[idx].set_ylabel(r'$\Lambda$')
        
        # Shifted panel labels further left (x = -0.18) so they don't clash with the title
        axes[idx].text(-0.18, 1.05, panel_labels[idx], transform=axes[idx].transAxes, 
                       fontsize=28, fontweight='bold', va='top', ha='right')

    # --- 4. UNIFIED LEGEND ---
    # Extract handles from the last axis
    handles, labels = axes[-1].get_legend_handles_labels()
    
    # Place a single legend centrally above the entire figure
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.15), 
               ncol=3, frameon=False)

    # Adjust layout to pull graphs down, making room for the legend above
    plt.tight_layout()
    fig.subplots_adjust(top=0.85)
    
    # Save a high-res publication copy (bbox_inches='tight' prevents legend cut-off)
    plt.savefig('adiabatic_collapse_figure.jpeg', dpi=600, bbox_inches='tight')
    plt.show()