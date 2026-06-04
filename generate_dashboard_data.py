import pandas as pd
import numpy as np
import json
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('dataset.csv')
df['log10_pressure'] = np.log10(df['pressure_mTorr'])
df['z_cm_sq']        = df['z_cm']**2
df['log_thrust']     = np.log10(df['Thrust_mN'].clip(lower=1e-3))
df['nw_e8_fill0']    = df['nw_e8'].fillna(0)
df['Tw_eV_fill0']    = df['Tw_eV'].fillna(0)

out = {}
profiles = {}
for p, gdf in df.groupby('pressure_mTorr'):
    gdf_sorted = gdf.sort_values('z_cm')
    profiles[str(p)] = {
        'z':      gdf_sorted['z_cm'].tolist(),
        'ne':     gdf_sorted['ne_e11'].tolist(),
        'Te':     gdf_sorted['Te_eV'].tolist(),
        'Vp':     gdf_sorted['Vp_eV'].tolist(),
        'Thrust': gdf_sorted['Thrust_mN'].tolist(),
        'Isp':    gdf_sorted['Isp_s'].tolist(),
        'nw':     gdf_sorted['nw_e8_fill0'].tolist(),
    }
out['profiles'] = profiles

out['ml_results'] = {
    'models': ['Linear Ridge (poly-2)', 'Random Forest', 'Gradient Boosting', 'MLP Neural Net'],
    'surrogate_r2':   [0.3729, 0.3550, 0.3345, 0.3437],
    'surrogate_rmse': [5.83,   5.92,   6.01,   5.97],
    'phys_r2':   [None, 0.7076, 0.7395, None],
    'phys_rmse': [None, 3.98,   3.76,   None],
    'note': 'Leave-One-Pressure-Out CV | Plume region (z≥0) | log(Thrust) target'
}

exit_records = []
for p, gdf in df[df.z_cm >= 0].groupby('pressure_mTorr'):
    gdf = gdf.dropna(subset=['Thrust_mN'])
    if gdf.empty: continue
    idx = (gdf['z_cm'] - 10.0).abs().idxmin()
    r   = gdf.loc[idx]
    exit_records.append({
        'pressure': p,
        'Thrust_mN': round(r['Thrust_mN'], 3),
        'Isp_s':    round(r['Isp_s'],    1),
        'Te_eV':    round(r['Te_eV'],    2),
        'ne_e11':   round(r['ne_e11'],   3),
    })
out['exit_performance'] = exit_records

PHYS = ['log10_pressure', 'z_cm', 'z_cm_sq', 'ne_e11', 'Te_eV', 'Vp_eV', 'nw_e8_fill0']
plume = df[df.z_cm >= 0].dropna(subset=['log_thrust','Te_eV','ne_e11','Vp_eV'])
y = plume['log_thrust'].values
SURR = ['log10_pressure', 'z_cm', 'z_cm_sq']
Xs = plume[SURR].values

pipe_s = Pipeline([
    ('sc', StandardScaler()),
    ('r',  GradientBoostingRegressor(n_estimators=500, learning_rate=0.03, max_depth=5, random_state=42))
])
pipe_s.fit(Xs, y)

pressures = np.linspace(0.18, 1.10, 200)
z_fixed   = 10.0
Xpred = np.column_stack([np.log10(pressures), np.full(200, z_fixed), np.full(200, z_fixed**2)])
thrust_pred = 10**pipe_s.predict(Xpred)
out['pressure_sweep'] = {
    'pressures': pressures.tolist(),
    'thrusts':   thrust_pred.tolist(),
    'exit_z':    z_fixed,
    'optimal_p': float(pressures[np.argmax(thrust_pred)]),
    'max_thrust': float(thrust_pred.max()),
}

p_range = np.linspace(0.18, 1.10, 40)
z_range = np.linspace(0, 50, 60)
PG, ZG  = np.meshgrid(p_range, z_range, indexing='ij')
Xhm = np.column_stack([np.log10(PG.ravel()), ZG.ravel(), ZG.ravel()**2])
TH  = 10**pipe_s.predict(Xhm).reshape(len(p_range), len(z_range))
TH  = np.clip(TH, 0, None)
out['heatmap'] = {
    'pressures': p_range.tolist(),
    'z_vals':    z_range.tolist(),
    'thrust_grid': TH.tolist(),
    'global_max_p': float(p_range[np.unravel_index(TH.argmax(), TH.shape)[0]]),
    'global_max_z': float(z_range[np.unravel_index(TH.argmax(), TH.shape)[1]]),
    'global_max_t': float(TH.max()),
}

out['dataset_info'] = {
    'n_samples': int(len(df)),
    'pressures': [0.20, 0.30, 0.50, 0.75, 1.00],
    'z_range': [float(df.z_cm.min()), float(df.z_cm.max())],
    'thrust_range': [round(df.Thrust_mN.min(),2), round(df.Thrust_mN.max(),2)],
    'Isp_range': [round(df.Isp_s.min(),1), round(df.Isp_s.max(),1)],
    'gas': 'Argon (assumed)',
    'area_cm2': round(np.pi*(7.35)**2, 2),
}

with open('dashboard_data.json', 'w') as f:
    json.dump(out, f, allow_nan=True)