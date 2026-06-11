"""
explore_data.py — 6-Model Visualization Matrices
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy.interpolate import griddata
import os

COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
MODELS = {
    'M1_Bohm': ('Thrust_Bohm_mN', 'crimson', '--'),
    'M2_Kinetic_Naive': ('Thrust_Kinetic_Naive_mN', 'gray', ':'),
    'M3_MassConserved': ('Thrust_MassConserved_mN', 'steelblue', '-.'),
    'M4_DynamicSonic': ('Thrust_DynamicSonic_mN', 'darkorchid', '-'),
    'M5_Fluid_Dyn': ('Thrust_Fluid_Dyn_mN', 'darkorange', (0, (3, 1, 1, 1))),
    'M6_Fluid_z0': ('Thrust_Fluid_z0_mN', 'goldenrod', (0, (5, 1)))
}

def plot_base(df):
    for col, ylab, fn in [('ne_e11','ne [x10^11 cm^-3]','profile_ne.png'), ('Te_eV','Te [eV]','profile_Te.png'), ('Vp_eV','Vp [V]','profile_Vp.png')]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for c, (p, gdf) in zip(COLORS, df.groupby('pressure_mTorr')):
            v = gdf.dropna(subset=[col]).sort_values('z_cm')
            ax.plot(v['z_cm'], v[col], marker='o', color=c, label=f'{p} mT')
        ax.axvline(0, color='k', linestyle=':'); ax.set(xlabel='z [cm]', ylabel=ylab)
        ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(f'results/{fn}', dpi=150); plt.close()

def plot_thrust(df):
    pressures = sorted(df['pressure_mTorr'].unique())
    for name, (col, c, ls) in MODELS.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        for colr, p in zip(COLORS, pressures):
            v = df[df['pressure_mTorr'] == p].dropna(subset=[col]).sort_values('z_cm')
            ax.plot(v['z_cm'], v[col], marker='o', color=colr, label=f'{p} mT')
        ax.axvline(0, color='k', linestyle=':'); ax.set(xlabel='z [cm]', ylabel='Thrust [mN]', title=name)
        ax.legend(); ax.grid(True, alpha=0.3); plt.tight_layout(); plt.savefig(f'results/profile_Thrust_{name}.png', dpi=150); plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    for i, (ax, p) in enumerate(zip(axes.flatten()[:5], pressures)):
        v = df[df['pressure_mTorr'] == p].sort_values('z_cm')
        for name, (col, c, ls) in MODELS.items():
            ax.plot(v['z_cm'], v[col], color=c, linestyle=ls, linewidth=2, label=name.split('_',1)[1])
        ax.axvline(0, color='k', linestyle=':'); ax.set(xlabel='z [cm]', title=f'{p} mTorr Profile')
        ax.grid(True, alpha=0.3)
        if i == 0: ax.legend()
    fig.delaxes(axes.flatten()[5]); plt.tight_layout(); plt.savefig('results/profile_Thrust_comparison_all.png', dpi=150); plt.close()

def plot_heatmaps_and_corr(df):
    mats, cmats = {}, {}
    for name, (col, _, _) in MODELS.items():
        plume = df.dropna(subset=[col, 'z_cm', 'pressure_mTorr']).copy()
        if plume.empty: continue
        ZG, PG = np.meshgrid(np.linspace(0, 50, 100), np.linspace(0.2, 1.0, 100))
        TF = griddata((plume['z_cm'], plume['pressure_mTorr']), plume[col], (ZG, PG), method='cubic')
        mats[name] = (ZG, PG, TF)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        cf = ax.contourf(ZG, PG, TF, levels=25, cmap='inferno')
        fig.colorbar(cf, ax=ax); ax.set(xlabel='z [cm]', ylabel='Pressure', title=name)
        plt.tight_layout(); plt.savefig(f'results/thrust_heatmap_{name}.png', dpi=150); plt.close()
        
        c_mat = df[['pressure_mTorr', 'z_cm', 'ne_e11', 'Te_eV', 'Vp_eV', col]].corr()
        cmats[name] = c_mat
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(c_mat, mask=np.triu(np.ones_like(c_mat, dtype=bool)), annot=True, cmap='coolwarm', ax=ax)
        plt.tight_layout(); plt.savefig(f'results/correlation_{name}.png', dpi=150); plt.close()

    fig, axes = plt.subplots(2, 3, figsize=(24, 12))
    for ax, (name, (ZG, PG, TF)) in zip(axes.flatten(), mats.items()):
        fig.colorbar(ax.contourf(ZG, PG, TF, levels=25, cmap='inferno'), ax=ax); ax.set(title=name)
    plt.tight_layout(); plt.savefig('results/thrust_heatmap_comparison.png', dpi=150); plt.close()
    
    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    for ax, (name, c_mat) in zip(axes.flatten(), cmats.items()):
        sns.heatmap(c_mat, mask=np.triu(np.ones_like(c_mat, dtype=bool)), annot=True, cmap='coolwarm', ax=ax); ax.set(title=name)
    plt.tight_layout(); plt.savefig('results/correlation_comparison.png', dpi=150); plt.close()

def plot_exit(df):
    records = []
    for p, gdf in df[df['z_cm'] >= 0].groupby('pressure_mTorr'):
        if not gdf.empty:
            r = gdf.loc[(gdf['z_cm'] - 10.0).abs().idxmin()]
            records.append({'P': p, **{name: r[col] for name, (col, _, _) in MODELS.items()}})
    edf = pd.DataFrame(records)
    x = np.arange(len(edf))
    
    for name, (_, c, _) in MODELS.items():
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(x, edf[name], color=c, edgecolor='k'); ax.set(xticks=x, xticklabels=edf['P'], title=name)
        plt.tight_layout(); plt.savefig(f'results/exit_performance_{name}.png', dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(16, 6)); w = 0.12
    for i, (name, (_, c, _)) in enumerate(MODELS.items()):
        ax.bar(x + (i - 2.5)*w, edf[name], width=w, label=name.split('_',1)[1], color=c)
    ax.set(xticks=x, xticklabels=edf['P'], title='Exit Plane Comparison (z=10)'); ax.legend()
    plt.tight_layout(); plt.savefig('results/exit_performance_comparison.png', dpi=150); plt.close()

def main():
    print("\n--- DATA VISUALIZATION MATRIX ---")
    df = pd.read_csv('dataset.csv')
    os.makedirs('results', exist_ok=True)
    plot_base(df); plot_thrust(df); plot_heatmaps_and_corr(df); plot_exit(df)
    print("✓ Matrices generated.")

if __name__ == '__main__':
    main()