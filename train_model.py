"""
train_model.py — 168-Pipeline Neural Architecture Search
Evaluates 4 Information Routing Architectures x 4 ML Algorithms across 6 Targets.
Outputs full verbose logging for absolute transparency.
"""
import pandas as pd
import numpy as np
import pickle
from scipy.integrate import cumulative_trapezoid as cumtrapz
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

def get_base_models(seed=42):
    return {
        'LR':  Ridge(alpha=1.0),
        'RF':  RandomForestRegressor(n_estimators=50, max_depth=5, random_state=seed),
        'GBM': GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=seed),
        'MLP': MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=400, random_state=seed)
    }

def eval_physics_formula(t_name, z_cm, S_pred):
    A = np.pi * (0.0735)**2
    ne_SI = np.clip(S_pred[:, 0], 1e-3, None) * 1e17
    Te_J  = np.clip(S_pred[:, 1], 1e-3, None) * 1.6e-19
    Vp    = S_pred[:, 2]
    
    Pe = ne_SI * Te_J
    cs = np.sqrt(Te_J / 6.68e-26)
    
    if t_name == 'M1_Bohm':
        return (Pe * A) * 1e3
        
    elif t_name == 'M2_Kinetic_Naive':
        V_drop = np.clip(np.max(Vp) - Vp, 0, None)
        v = np.sqrt((Te_J + 2 * 1.6e-19 * V_drop) / 6.68e-26)
        return (ne_SI * 6.68e-26 * v**2 * A) * 1e3
        
    elif t_name in ['M3_MassConserved', 'M6_Fluid_z0']:
        idx = np.abs(z_cm - 0.0).argmin()
        mdot = ne_SI[idx] * 6.68e-26 * cs[idx] * A
        if t_name == 'M3_MassConserved':
            V_drop = np.clip(Vp[idx] - Vp, 0, None)
            v = np.sqrt(cs[idx]**2 + (2 * 1.6e-19 * V_drop) / 6.68e-26)
            return (mdot * v) * 1e3
        else:
            dP_dz = np.gradient(Pe, z_cm * 0.01)
            added = cumtrapz(-A * dP_dz, z_cm * 0.01, initial=0)
            return (Pe[idx] * A + (added - added[idx])) * 1e3
            
    elif t_name in ['M4_DynamicSonic', 'M5_Fluid_Dyn']:
        V_glob = np.clip(np.max(Vp) - Vp, 0, None)
        Mach = np.sqrt(2 * 1.6e-19 * V_glob / 6.68e-26) / cs
        valid = z_cm > -3.5
        if not np.any(valid): idx = 0
        else: idx = np.where(valid)[0][np.abs(Mach[valid] - 1.0).argmin()]
        
        mdot = ne_SI[idx] * 6.68e-26 * cs[idx] * A
        if t_name == 'M4_DynamicSonic':
            V_drop = np.clip(Vp[idx] - Vp, 0, None)
            v = np.sqrt(cs[idx]**2 + (2 * 1.6e-19 * V_drop) / 6.68e-26)
            return (mdot * v) * 1e3
        else:
            dP_dz = np.gradient(Pe, z_cm * 0.01)
            added = cumtrapz(-A * dP_dz, z_cm * 0.01, initial=0)
            return (Pe[idx] * A + (added - added[idx])) * 1e3

def run_cv(X, Y_state, y_target, groups, routing, m1_name, m2_name, t_name):
    logo = LeaveOneGroupOut()
    y_pred = np.zeros_like(y_target)
    m1_dict = get_base_models()
    m2_dict = get_base_models()
    
    for train, test in logo.split(X, y_target, groups):
        test = test[np.argsort(X[test, 1])] # Sort for gradients
        
        if routing == 'Direct':
            pipe = Pipeline([('sc', StandardScaler()), ('r', m1_dict[m1_name])])
            pipe.fit(X[train], y_target[train])
            y_pred[test] = pipe.predict(X[test])
            
        elif routing == 'MTL':
            pipe = Pipeline([('sc', StandardScaler()), ('r', MultiOutputRegressor(m1_dict[m1_name]))])
            Y_multi = np.column_stack([Y_state, y_target])
            pipe.fit(X[train], Y_multi[train])
            y_pred[test] = pipe.predict(X[test])[:, -1]
            
        elif routing == 'Formula':
            pipe = Pipeline([('sc', StandardScaler()), ('r', MultiOutputRegressor(m1_dict[m1_name]))])
            pipe.fit(X[train], Y_state[train])
            s_pred = pipe.predict(X[test])
            try:
                raw_pred = eval_physics_formula(t_name, X[test, 1], s_pred)
                y_pred[test] = np.log10(np.clip(raw_pred, 1e-3, None))
            except Exception:
                y_pred[test] = -3.0
                
        elif routing == 'Cascade':
            s1 = Pipeline([('sc', StandardScaler()), ('r', MultiOutputRegressor(m1_dict[m1_name]))])
            s2 = Pipeline([('sc', StandardScaler()), ('r', m2_dict[m2_name])])
            s1.fit(X[train], Y_state[train])
            s2.fit(np.hstack([X[train], Y_state[train]]), y_target[train])
            s_pred = s1.predict(X[test])
            y_pred[test] = s2.predict(np.hstack([X[test], s_pred]))

    y_real = 10**y_target
    yp_real = 10**np.clip(y_pred, -2, 5) # Buffer for failed fluids
    return r2_score(y_real, yp_real)

def train_final(X, Y_state, y_target, routing, m1_name, m2_name):
    m1_dict = get_base_models()
    if routing == 'Direct':
        return Pipeline([('sc', StandardScaler()), ('r', m1_dict[m1_name])]).fit(X, y_target), None
    elif routing == 'MTL':
        return Pipeline([('sc', StandardScaler()), ('r', MultiOutputRegressor(m1_dict[m1_name]))]).fit(X, np.column_stack([Y_state, y_target])), None
    elif routing == 'Formula':
        return Pipeline([('sc', StandardScaler()), ('r', MultiOutputRegressor(m1_dict[m1_name]))]).fit(X, Y_state), None
    elif routing == 'Cascade':
        s1 = Pipeline([('sc', StandardScaler()), ('r', MultiOutputRegressor(m1_dict[m1_name]))]).fit(X, Y_state)
        s2 = Pipeline([('sc', StandardScaler()), ('r', get_base_models()[m2_name])]).fit(np.hstack([X, Y_state]), y_target)
        return s1, s2

def main():
    print("\n=== THE 168-PIPELINE ARCHITECTURE SEARCH ===")
    df = pd.read_csv('dataset.csv')
    df = df[(df['z_cm'] >= 0)].copy()
    
    INP = ['log10_pressure', 'z_cm', 'z_cm_sq']
    STA = ['ne_e11', 'Te_eV', 'Vp_eV']
    df['log10_pressure'] = np.log10(df['pressure_mTorr'])
    df['z_cm_sq'] = df['z_cm']**2
    
    TARGET_MAP = {
        'M1_Bohm': 'Thrust_Bohm_mN',
        'M2_Kinetic_Naive': 'Thrust_Kinetic_Naive_mN',
        'M3_MassConserved': 'Thrust_MassConserved_mN',
        'M4_DynamicSonic': 'Thrust_DynamicSonic_mN',
        'M5_Fluid_Dyn': 'Thrust_Fluid_Dyn_mN',
        'M6_Fluid_z0': 'Thrust_Fluid_z0_mN'
    }
    algs = ['LR', 'RF', 'GBM', 'MLP']

    for t_name, col_name in TARGET_MAP.items():
        df_clean = df.dropna(subset=INP + STA + [col_name]).copy()
        if df_clean.empty: continue
        X, Ys = df_clean[INP].values, df_clean[STA].values
        groups = df_clean['pressure_group'].values
        y = np.log10(df_clean[col_name].clip(lower=1e-3)).values
        
        print(f"\nEvaluating Target: {t_name}")
        best_r2 = -999; best_desc = ""; best_rout = ""; best_m1 = ""; best_m2 = ""
        
        # Paths 1, 2, 3
        for rout in ['Direct', 'MTL', 'Formula']:
            for alg in algs:
                r2 = run_cv(X, Ys, y, groups, rout, alg, None, t_name)
                desc = f"[{rout}] {alg}"
                print(f"  {desc:<25} R²: {r2:7.4f}")
                if r2 > best_r2: best_r2, best_desc, best_rout, best_m1 = r2, desc, rout, alg
                
        # Path 4
        for a1 in algs:
            for a2 in algs:
                r2 = run_cv(X, Ys, y, groups, 'Cascade', a1, a2, t_name)
                desc = f"[Cascade] {a1} -> {a2}"
                print(f"  {desc:<25} R²: {r2:7.4f}")
                if r2 > best_r2: best_r2, best_desc, best_rout, best_m1, best_m2 = r2, desc, 'Cascade', a1, a2
                
        print(f"  >>> WINNER FOR {t_name}: {best_desc} (R²: {best_r2:.4f})")
        
        # Save Winner
        m1_fit, m2_fit = train_final(X, Ys, y, best_rout, best_m1, best_m2)
        with open(f'model_{t_name}.pkl', 'wb') as f:
            pickle.dump({'routing': best_rout, 'm1': m1_fit, 'm2': m2_fit, 't_name': t_name}, f)

if __name__ == '__main__':
    main()