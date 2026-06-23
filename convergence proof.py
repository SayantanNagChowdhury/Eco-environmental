#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 16 17:04:28 2026

@author: sayantannagchowdhury
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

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
np.random.seed(42)

styles = {
    'Predator-Prey':         {'color': 'blue',   'linestyle': '-'},
    'Competition-Mutualism': {'color': 'red',    'linestyle': '--'},
    'Random':                {'color': 'purple', 'linestyle': ':'}
}

def get_matrices(S, sigma, C, net_type):
    mat1, mat2 = np.zeros((S, S)), np.zeros((S, S))
    for i in range(S):
        for j in range(i+1, S):
            if np.random.rand() < C:
                g1, g2 = abs(np.random.normal(0, sigma/np.sqrt(S))), abs(np.random.normal(0, sigma/np.sqrt(S)))
                if net_type == 'Predator-Prey':
                    if np.random.rand() < 0.5: mat1[i,j], mat1[j,i] = g1, -g2; mat2[i,j], mat2[j,i] = g1, -g2
                    else: mat1[i,j], mat1[i,j] = -g1, g2; mat2[i,j], mat2[j,i] = -g1, g2
                elif net_type == 'Competition-Mutualism':
                    if np.random.rand() < 0.5: mat1[i,j], mat1[j,i] = g1, g2; mat2[i,j], mat2[j,i] = g1, g2
                    else: mat1[i,j], mat1[i,j] = -g1, -g2; mat2[i,j], mat2[j,i] = -g1, -g2
                else:
                    mat1[i,j], mat1[j,i] = np.random.normal(0, sigma/np.sqrt(S)), np.random.normal(0, sigma/np.sqrt(S))
                    mat2[i,j], mat2[j,i] = np.random.normal(0, sigma/np.sqrt(S)), np.random.normal(0, sigma/np.sqrt(S))
    return mat1, mat2

# --- SETUP FIGURE ---
fig, axs = plt.subplots(1, 2, figsize=(16, 6))
omega_values = [0.1, 0.01]
panel_labels = ['(a)', '(b)']

# --- LOOP OVER OMEGAS ---
for idx, omega in enumerate(omega_values):
    ax = axs[idx]
    
    # We generate matrices once per network to keep comparison fair
    for nt in ['Predator-Prey', 'Competition-Mutualism', 'Random']:
        B0, H = get_matrices(S, sigma, C, nt)
        I = np.eye(S)
        
        def rhs(t, x): return (-d*I + B0 + eps * np.cos(omega*t) * H) @ x
        
        x = np.random.randn(S); x /= np.linalg.norm(x)
        times, lambdas = [], []
        growth = 0.0
        
        for step in range(int(Tmax/renorm_time)):
            sol = solve_ivp(rhs, [step, step+renorm_time], x, method='RK45')
            x = sol.y[:, -1]; normx = np.linalg.norm(x); growth += np.log(normx); x /= normx
            times.append((step+1)*renorm_time); lambdas.append(growth / ((step+1)*renorm_time))
        
        ax.plot(times, lambdas, label=nt, color=styles[nt]['color'], linestyle=styles[nt]['linestyle'])
    
    # --- FORMATTING EACH SUBPLOT ---
    ax.set_title(f'{panel_labels[idx]} $\omega = {omega}$', loc='left', fontweight='bold', fontsize=20)
    ax.set_xlabel(r'$t$')
    ax.grid(True, linestyle=':', alpha=0.6)
    if idx == 0:
        ax.set_ylabel(r'$\Lambda$')
        ax.legend(frameon=True, fontsize=12)

plt.tight_layout()
plt.savefig("Convergence_Freq_Comparison.jpeg", dpi=600, bbox_inches='tight')
plt.show()