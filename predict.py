"""
predict.py — Operational Inference Terminal (Nested Cascade Matrix)
Integrates dynamic CEX survival tracking and nested 2D matrices 
(Magnetic Area Constriction x Cosine Divergence) to bound thrust outputs.
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
from scipy.integrate import cumulative_trapezoid as cumtrapz

warnings.filterwarnings('ignore')

TARGETS = ['M1_Bohm', 'M2_Kinetic_Naive', 'M3_MassConserved', 'M4_DynamicSonic', 'M5_Fluid_Dyn', 'M6_Fluid_z0']

# CORRECTED PHYSICAL GEOMETRY (Verma et al. 2020)
R_CEPS = 0.0425  # 4.25 cm
AREA = np.pi * (R_CEPS)**2

def get_divergence_efficiency(theta_degrees):
    """Calculates the cosine loss scalar for a given divergence half-angle."""
    return (1.0 + np.cos(np.radians(theta_degrees))) / 2.0

def get_cex_efficiency(p_mtorr, z_cm):
    """
    Calculates the exponential survival probability of fast ions against CEX.
    Assuming Tg = 300K, sigma_cex = 5e-19 m^2.
    """
    if z_cm <= 0: 
        return 1.0  # CEX destruction tracked primarily in the plume
    lambda_cex_cm = 6.23 / p_mtorr
    return np.exp(-z_cm / lambda_cex_cm)

def eval_physics_formula(t_name, z_cm, S_pred):
    ne_SI = np.clip(S_pred[:, 0], 1e-3, None) * 1e17
    Te_J  = np.clip(S_pred[:, 1], 1e-3, None) * 1.6e-19
    Vp    = S_pred[:, 2]
    
    Pe = ne_SI * Te_J
    cs = np.sqrt(Te_J / 6.68e-26)
    
    if t_name == 'M1_Bohm': 
        return (Pe * AREA) * 1e3
    elif t_name == 'M2_Kinetic_Naive':
        V_drop = np.clip(np.max(Vp) - Vp, 0, None)
        v = np.sqrt((Te_J + 2 * 1.6e-19 * V_drop) / 6.68e-26)
        return (ne_SI * 6.68e-26 * v**2 * AREA) * 1e3
    elif t_name in ['M3_MassConserved', 'M6_Fluid_z0']:
        idx = np.abs(z_cm - 0.0).argmin()
        mdot = ne_SI[idx] * 6.68e-26 * cs[idx] * AREA
        if t_name == 'M3_MassConserved':
            V_drop = np.clip(Vp[idx] - Vp, 0, None)
            v = np.sqrt(cs[idx]**2 + (2 * 1.6e-19 * V_drop) / 6.68e-26)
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
            V_drop = np.clip(Vp[idx] - Vp, 0, None)
            v = np.sqrt(cs[idx]**2 + (2 * 1.6e-19 * V_drop) / 6.68e-26)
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

def load_models():
    models = {}
    for name in TARGETS:
        if os.path.exists(f'model_{name}.pkl'):
            with open(f'model_{name}.pkl', 'rb') as f: models[name] = pickle.load(f)
    return models

def query_thrust(models, p_val, z_val):
    z_profile = np.linspace(-4, 50, 500)
    X_profile = np.column_stack([np.full(500, np.log10(p_val)), z_profile, z_profile**2])
    target_idx = np.abs(z_profile - z_val).argmin()
    
    results = {}
    for name, m_data in models.items():
        try: results[name] = predict_smart(m_data, X_profile)[target_idx]
        except Exception: results[name] = float('nan')
    return z_profile[target_idx], results

def main():
    print("="*75)
    print(" CEPS THRUSTER: OPERATIONAL INFERENCE TERMINAL (NESTED CASCADE)")
    print("="*75)
    models = load_models()
    if not models: return print("CRITICAL: No trained models found.")

    # Pre-calculate divergence scalars
    div_scalars = {angle: get_divergence_efficiency(angle) for angle in [15, 20, 30]}

    while True:
        try:
            p_in = input("Enter Pressure (mTorr) [0.18 - 1.10] : ")
            if p_in.lower() == 'exit': break
            p_val = float(p_in)
            
            z_in = input("Enter Axial z (cm)    [-4.0 - 50.0] : ")
            if z_in.lower() == 'exit': break
            
            actual_z, results = query_thrust(models, p_val, float(z_in))
            eta_cex = get_cex_efficiency(p_val, actual_z)
            mfp = 6.23 / p_val
            
            print(f"\n--- PREDICTED THRUST VECTOR @ (P={p_val:.2f} mTorr, z={actual_z:.2f} cm) ---")
            print(f"CEX Survival Probability: {eta_cex*100:.1f}% (Mean Free Path: {mfp:.2f} cm)")
            print("-" * 75)
            
            for name, raw_thrust in results.items():
                print(f"\n  [{name}]")
                if np.isnan(raw_thrust):
                    print("    [MATH ERROR - Derivative/Integration Failure]")
                    continue
                
                # Apply base CEX destruction
                t_cex = raw_thrust * eta_cex
                
                print(f"    Raw ML 1D Thrust (Full Area, 0 CEX, 0° Div) : {raw_thrust:>7.2f} mN")
                print(f"    + Collision Loss (CEX Applied)              : {t_cex:>7.2f} mN")
                print(f"    + Geometric Cascades (Area x Divergence):")
                
                # Nested Area and Divergence Sweep
                for area_ratio, label in [(1.0, "100% (Full)"), (0.5, " 50% (Mod.)"), (0.1, " 10% (Sev.)")]:
                    t_area = t_cex * area_ratio
                    t_15 = t_area * div_scalars[15]
                    t_20 = t_area * div_scalars[20]
                    t_30 = t_area * div_scalars[30]
                    
                    print(f"      -> {label} Area | 15°: {t_15:>6.2f} mN | 20°: {t_20:>6.2f} mN | 30°: {t_30:>6.2f} mN")
                    
            print("\n" + "=" * 75 + "\n")
        except ValueError: print("[!] Invalid input.\n")
        except KeyboardInterrupt: break

if __name__ == '__main__':
    main()