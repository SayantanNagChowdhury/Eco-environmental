#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 16 15:15:12 2026

@author: sayantannagchowdhury
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =====================================================
# SIMULATION PARAMETERS
# =====================================================

Tmax = 7000        # Main measurement time
renorm_time = 1.0  # Time step for re-normalization
warmup_steps = 100  # Transient steps before tracking growth

# Baseline Default Parameters
# (These are used when a parameter is NOT the one being swept)
S_def = 100
d_def = 0.5
sigma_def = 0.8
C_def = 0.4
eps_def = 2.0
omega_def = 0.01

np.random.seed(42)

interaction_types = ['Predator-Prey', 'Competition-Mutualism', 'Random']
colors = {'Predator-Prey': 'blue', 'Competition-Mutualism': 'red', 'Random': 'green'}
markers = {'Predator-Prey': 'o', 'Competition-Mutualism': 's', 'Random': '^'}

# =====================================================
# MATRIX GENERATOR
# =====================================================

def generate_matrices(S, sigma, C, net_type):
    """Generates B0 and H based on the specified biological symmetry."""
    matrices = []
    
    for _ in range(2): # Generate twice: once for B0, once for H
        mat = np.zeros((S, S))
        
        if net_type == 'Random':
            mat = np.random.normal(0, sigma/np.sqrt(S), (S,S))
            mask = (np.random.rand(S,S) < C)
            mat *= mask
            np.fill_diagonal(mat, 0)
            
        else:
            for i in range(S):
                for j in range(i+1, S):
                    if np.random.rand() < C:
                        g1 = abs(np.random.normal(0, sigma/np.sqrt(S)))
                        g2 = abs(np.random.normal(0, sigma/np.sqrt(S)))
                        
                        if net_type == 'Predator-Prey': # Anti-symmetric
                            if np.random.rand() < 0.5:
                                mat[i,j] = g1; mat[j,i] = -g2
                            else:
                                mat[i,j] = -g1; mat[j,i] = g2
                                
                        elif net_type == 'Competition-Mutualism': # Symmetric
                            if np.random.rand() < 0.5:
                                mat[i,j] = g1; mat[j,i] = g2
                            else:
                                mat[i,j] = -g1; mat[j,i] = -g2
        matrices.append(mat)
        
    return matrices[0], matrices[1]

# =====================================================
# LYAPUNOV EXPONENT CALCULATOR
# =====================================================

def compute_lambda(d, sigma, C, eps, omega, S, net_type):
    """Numerically calculates the largest Lyapunov exponent."""
    
    B0, H = generate_matrices(S, sigma, C, net_type)
    I = np.eye(S)
    
    def rhs(t, x):
        A = -d*I + B0 + eps * np.cos(omega*t) * H
        return A @ x
    
    # 1. Initialize
    x = np.random.randn(S)
    x /= np.linalg.norm(x)
    
    # 2. Warm-up Phase
    t_warmup = 0.0
    for _ in range(warmup_steps):
        sol = solve_ivp(rhs, [t_warmup, t_warmup+renorm_time], x, method='RK45')
        x = sol.y[:, -1]
        x /= np.linalg.norm(x)
        t_warmup += renorm_time
        
    # 3. Measurement Phase
    growth = 0.0
    t = t_warmup
    t_end = t_warmup + Tmax 
    
    while t < t_end:
        sol = solve_ivp(rhs, [t, t+renorm_time], x, method='RK45')
        x = sol.y[:, -1]
        normx = np.linalg.norm(x)
        growth += np.log(normx)
        x /= normx
        t += renorm_time
        
    return growth / Tmax

# =====================================================
# PARAMETER SWEEPS SETUP
# =====================================================

points = 20 # High resolution for publication-ready smooth curves

sweeps = {
    'omega': np.logspace(-3, 1, points),              # 10^-3 to 10^1
    'd': np.linspace(0.0, 2.0, points),               # 0.0 to 2.0
    'eps': np.linspace(0.0, 4.0, points),             # 0.0 to 4.0
    'sigma': np.linspace(0.1, 2.0, points),           # 0.1 to 2.0
    'C': np.linspace(0.1, 1.0, points),               # 0.1 to 1.0
    'S': np.linspace(10, 1000, points, dtype=int)     # 10 to 1000 (must be integers!)
}

results = {param: {nt: [] for nt in interaction_types} for param in sweeps}

# =====================================================
# RUN COMPUTATIONS
# =====================================================

print(f"Running parameter sweeps (Tmax={Tmax}). This may take a while...")

for nt in interaction_types:
    print(f"\nEvaluating network type: {nt}")
    
    print("  Sweeping omega...")
    for val in sweeps['omega']:
        results['omega'][nt].append(compute_lambda(d_def, sigma_def, C_def, eps_def, val, S_def, nt))
        
    print("  Sweeping d...")
    for val in sweeps['d']:
        results['d'][nt].append(compute_lambda(val, sigma_def, C_def, eps_def, omega_def, S_def, nt))
        
    print("  Sweeping eps...")
    for val in sweeps['eps']:
        results['eps'][nt].append(compute_lambda(d_def, sigma_def, C_def, val, omega_def, S_def, nt))
        
    print("  Sweeping sigma...")
    for val in sweeps['sigma']:
        results['sigma'][nt].append(compute_lambda(d_def, val, C_def, eps_def, omega_def, S_def, nt))
        
    print("  Sweeping C...")
    for val in sweeps['C']:
        results['C'][nt].append(compute_lambda(d_def, sigma_def, val, eps_def, omega_def, S_def, nt))
        
    print("  Sweeping S...")
    for val in sweeps['S']:
        results['S'][nt].append(compute_lambda(d_def, sigma_def, C_def, eps_def, omega_def, val, nt))

# =====================================================
# PLOTTING THE 3x2 FIGURE (NO GREEN PALETTE)
# =====================================================

import matplotlib.ticker as ticker

# Updated color dictionary: replaced 'green' with 'purple'
colors = {'Predator-Prey': 'blue', 'Competition-Mutualism': 'red', 'Random': 'purple'}
markers = {'Predator-Prey': 'o', 'Competition-Mutualism': 's', 'Random': '^'}

plt.rcParams.update({
    'font.size': 14, 
    'axes.labelsize': 20,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16
})

fig, axs = plt.subplots(3, 2, figsize=(14, 16))
axs = axs.flatten()

panel_labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)']
keys = ['omega', 'd', 'eps', 'sigma', 'C', 'S']
x_labels = [r'$\omega$', r'$d$', r'$\varepsilon$', r'$\sigma$', r'$C$', r'$S$']

for i, key in enumerate(keys):
    ax = axs[i]
    
    for nt in interaction_types:
        ax.plot(sweeps[key], results[key][nt], marker=markers[nt], color=colors[nt], 
                label=nt, linewidth=2, markersize=8, alpha=0.8)
    
    if key == 'omega':
        ax.set_xscale('log')
    else:
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        
    ax.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.6)
    
    # Force exactly 5 bins on all y-axes
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
    
    # Clean axes
    ax.set_xlabel(x_labels[i], fontsize=18)
    ax.set_ylabel(r'$\Lambda$', fontsize=20) 
    ax.grid(True, linestyle=':', alpha=0.6)
    
    # Place bold (a), (b), (c) top-left
    ax.set_title(panel_labels[i], loc='left', fontsize=20, fontweight='bold', pad=10)
    
    # Legend in panel (d)
    if i == 3:
        ax.legend(loc='upper left', fontsize=14)

plt.tight_layout()
plt.savefig("Parameter_Sweeps_1D_NoGreen.jpeg", dpi=600, bbox_inches='tight')
print("\nPlot saved as Parameter_Sweeps_1D_NoGreen.jpeg")
plt.show()