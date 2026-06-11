"""
optimize.py — Architecture-Aware Optimization
Dynamically handles prediction logic based on the winning routing path.
Area scaled strictly to 0.0425 m radius.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os
from scipy.integrate import cumulative_trapezoid as cumtrapz
import warnings
warnings.filterwarnings('ignore')

AREA = np.pi * (0.0425)**2

def eval_physics_formula(t_name, z_cm, S_pred):
    ne_SI = np.clip(S_pred[:, 0], 1e-3, None) * 1e17
    Te_J  = np.clip(S_pred[:, 1], 1e-3, None) * 1.6e-19
    Vp    = S_pred[:, 2]
    Pe = ne_SI * Te_J
    cs = np.sqrt(Te_J / 6.68e-26)
    
    if t_name == 'M1_Bohm': return (Pe * AREA) * 1e3
    elif t_name == 'M2_Kinetic_Naive':
        v = np.sqrt((Te_J + 2 * 1.6e-19 * np.clip(np.max(Vp) - Vp, 0, None)) / 6.68e-26)
        return (ne_SI * 6.68e-26 * v**2 * AREA) * 1e3
    elif t_name in ['M3_MassConserved', 'M6_Fluid_z0']:
        idx = np.abs(z_cm - 0.0).argmin()
        mdot = ne_SI[idx] * 6.68e-26 * cs[idx] * AREA
        if t_name == 'M3_MassConserved':
            v = np.sqrt(cs[idx]**2 + (2 * 1.6e-19 * np.clip(Vp[idx] - Vp, 0, None)) / 6.68e-26)
            return (mdot * v) * 1e3
        else:
            dP_dz = np.gradient(Pe, z_cm * 0.01)
            added = cumtrapz(-AREA * dP_dz, z_cm * 0.01, initial=0)
            return (Pe[idx] * AREA + (added - added[idx])) * 1e3
    elif t_name in ['M4_DynamicSonic', 'M5_Fluid_Dyn']:
        V_glob = np.clip(np.max(Vp) - Vp, 0, None)
        Mach = np.sqrt(2 * 1.6e-19 * V_glob / 6.68e-26) / cs
        valid = z_cm > -3.5
        idx = np.where(valid)[0][np.abs(Mach[valid] - 1.0).argmin()] if np.any(valid) else 0
        mdot = ne_SI[idx] * 6.68e-26 * cs[idx] * AREA
        if t_name == 'M4_DynamicSonic':
            v = np.sqrt(cs[idx]**2 + (2 * 1.6e-19 * np.clip(Vp[idx] - Vp, 0, None)) / 6.68e-26)
            return (mdot * v) * 1e3
        else:
            dP_dz = np.gradient(Pe, z_cm * 0.01)
            added = cumtrapz(-AREA * dP_dz, z_cm * 0.01, initial=0)
            return (Pe[idx] * AREA + (added - added[idx])) * 1e3

def predict_smart(m_data, X):
    rout = m_data['routing']
    if rout == 'Direct': return 10**m_data['m1'].predict(X)
    elif rout == 'MTL': return 10**m_data['m1'].predict(X)[:, -1]
    elif rout == 'Formula': return eval_physics_formula(m_data['t_name'], X[:, 1], m_data['m1'].predict(X))
    elif rout == 'Cascade': return 10**m_data['m2'].predict(np.hstack([X, m_data['m1'].predict(X)]))

def build_predictions(m_data):
    p_1d = np.linspace(0.18, 1.10, 100)
    X_1d = np.column_stack([np.log10(p_1d), np.full(100, 10.0), np.full(100, 100.0)])
    t_1d = predict_smart(m_data, X_1d)

    p_2d = np.linspace(0.18, 1.10, 50)
    z_2d = np.linspace(0, 50, 50)
    PG, ZG = np.meshgrid(p_2d, z_2d, indexing='ij')
    X_2d = np.column_stack([np.log10(PG.ravel()), ZG.ravel(), ZG.ravel()**2])
    
    t_2d = np.zeros_like(PG.ravel())
    for p_val in np.unique(X_2d[:, 0]):
        mask = X_2d[:, 0] == p_val
        t_2d[mask] = predict_smart(m_data, X_2d[mask])
    
    return p_1d, t_1d, ZG, PG, t_2d.reshape(len(p_2d), len(z_2d))

def main():
    print("\n--- HIGH-RESOLUTION ROUTING-AWARE GRIDS ---")
    targets = ['M1_Bohm', 'M2_Kinetic_Naive', 'M3_MassConserved', 'M4_DynamicSonic', 'M5_Fluid_Dyn', 'M6_Fluid_z0']
    COLORS = ['crimson', 'gray', 'steelblue', 'darkorchid', 'darkorange', 'goldenrod']
    LS = ['--', ':', '-.', '-', (0, (3, 1, 1, 1)), (0, (5, 1))]
    
    res = {}
    for name, c, ls in zip(targets, COLORS, LS):
        if not os.path.exists(f'model_{name}.pkl'): continue
        with open(f'model_{name}.pkl', 'rb') as f: m_data = pickle.load(f)
        p1, t1, ZG, PG, t2 = build_predictions(m_data)
        res[name] = {'p1': p1, 't1': t1, 'ZG': ZG, 'PG': PG, 't2': t2, 'c': c, 'ls': ls}

        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(p1, t1, color=c)
        ax.set(xlabel='Pressure', ylabel='Thrust [mN]', title=f'{name} Sweep (z=10)')
        plt.tight_layout(); plt.savefig(f'results/optimal_pressure_sweep_{name}.png', dpi=150); plt.close()

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.colorbar(ax.contourf(ZG, PG, t2, levels=30, cmap='inferno'), ax=ax)
        ax.set(xlabel='z [cm]', ylabel='Pressure', title=f'{name} Heatmap')
        plt.tight_layout(); plt.savefig(f'results/optimization_heatmap_{name}.png', dpi=150); plt.close()

    if res:
        fig, ax = plt.subplots(figsize=(10, 6))
        for name, dat in res.items():
            ax.plot(dat['p1'], dat['t1'], label=name.split('_',1)[1], color=dat['c'], linestyle=dat['ls'], linewidth=2)
        ax.set(xlabel='Pressure', ylabel='Thrust [mN]', title='Optimal Architecture Sweep Comparison (z=10)')
        ax.legend(); plt.tight_layout(); plt.savefig('results/optimal_pressure_sweep_comparison.png', dpi=150); plt.close()

        fig, axes = plt.subplots(2, 3, figsize=(24, 12))
        for ax, (name, dat) in zip(axes.flatten(), res.items()):
            fig.colorbar(ax.contourf(dat['ZG'], dat['PG'], dat['t2'], levels=30, cmap='inferno'), ax=ax)
            ax.set(xlabel='z [cm]', ylabel='Pressure', title=name)
        fig.suptitle('Optimal Architecture Heatmap Evolution', fontweight='bold', fontsize=18)
        plt.tight_layout(); plt.savefig('results/optimization_heatmap_comparison.png', dpi=150); plt.close()
    print("✓ Grid optimization complete.")

if __name__ == '__main__':
    main()