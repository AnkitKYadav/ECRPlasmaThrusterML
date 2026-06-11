"""
predict_gui.py — Unified PIML Operational Dashboard
Cascades ML inference with Area Constriction, CEX, and Cosine Divergence.
"""
import tkinter as tk
from tkinter import ttk
import numpy as np
import pickle
import os
import warnings
from scipy.integrate import cumulative_trapezoid as cumtrapz
warnings.filterwarnings('ignore')

TARGETS = ['M1_Bohm', 'M2_Kinetic_Naive', 'M3_MassConserved', 'M4_DynamicSonic', 'M5_Fluid_Dyn', 'M6_Fluid_z0']
AREA = np.pi * (0.0425)**2

def get_divergence_efficiency(theta_degrees):
    return (1.0 + np.cos(np.radians(theta_degrees))) / 2.0

def get_cex_efficiency(p_mtorr, z_cm):
    if z_cm <= 0: return 1.0
    lambda_cex_cm = 6.23 / p_mtorr
    return np.exp(-z_cm / lambda_cex_cm)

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

class ThrusterGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("CEPS Thruster: PIML Operational Dashboard")
        self.root.geometry("850x750")
        self.models = {}
        for name in TARGETS:
            if os.path.exists(f'model_{name}.pkl'):
                with open(f'model_{name}.pkl', 'rb') as f: self.models[name] = pickle.load(f)
        self.create_widgets()
        self.update_predictions()

    def create_widgets(self):
        control_frame = ttk.LabelFrame(self.root, text="Operational & Structural Parameters", padding=(10, 10))
        control_frame.pack(fill="x", padx=10, pady=10)

        ttk.Label(control_frame, text="Pressure (mTorr):").grid(row=0, column=0, sticky="w")
        self.p_var = tk.DoubleVar(value=0.50)
        ttk.Scale(control_frame, from_=0.18, to=1.10, variable=self.p_var, orient="horizontal", command=self.update_predictions).grid(row=0, column=1, padx=10, sticky="ew")
        self.p_label = ttk.Label(control_frame, text="0.50"); self.p_label.grid(row=0, column=2)

        ttk.Label(control_frame, text="Axial Distance z (cm):").grid(row=1, column=0, sticky="w", pady=10)
        self.z_var = tk.DoubleVar(value=10.0)
        ttk.Scale(control_frame, from_=-4.0, to=50.0, variable=self.z_var, orient="horizontal", command=self.update_predictions).grid(row=1, column=1, padx=10, sticky="ew")
        self.z_label = ttk.Label(control_frame, text="10.00"); self.z_label.grid(row=1, column=2)
        
        ttk.Label(control_frame, text="Magnetic Constriction Area Ratio:").grid(row=2, column=0, sticky="w")
        self.area_var = tk.DoubleVar(value=1.0)
        ttk.Scale(control_frame, from_=0.10, to=1.00, variable=self.area_var, orient="horizontal", command=self.update_predictions).grid(row=2, column=1, padx=10, sticky="ew")
        self.area_label = ttk.Label(control_frame, text="1.00"); self.area_label.grid(row=2, column=2)
        
        ttk.Label(control_frame, text="Plume Divergence Half-Angle (°):").grid(row=3, column=0, sticky="w", pady=10)
        self.div_var = tk.DoubleVar(value=20.0)
        ttk.Scale(control_frame, from_=0.0, to=45.0, variable=self.div_var, orient="horizontal", command=self.update_predictions).grid(row=3, column=1, padx=10, sticky="ew")
        self.div_label = ttk.Label(control_frame, text="20.0"); self.div_label.grid(row=3, column=2)

        control_frame.columnconfigure(1, weight=1)

        output_frame = ttk.LabelFrame(self.root, text="Cascading Loss Analysis Matrix", padding=(10, 10))
        output_frame.pack(fill="both", expand=True, padx=10, pady=5)
        self.text_out = tk.Text(output_frame, height=22, bg="#111111", fg="#00E5FF", font=("Consolas", 11))
        self.text_out.pack(fill="both", expand=True)

    def update_predictions(self, *args):
        p_val, z_val, a_ratio, theta = round(self.p_var.get(), 2), round(self.z_var.get(), 2), round(self.area_var.get(), 2), round(self.div_var.get(), 1)
        self.p_label.config(text=f"{p_val:.2f}"); self.z_label.config(text=f"{z_val:.2f}")
        self.area_label.config(text=f"{a_ratio:.2f}"); self.div_label.config(text=f"{theta:.1f}°")
        
        if not self.models:
            self.text_out.delete(1.0, tk.END); self.text_out.insert(tk.END, "CRITICAL ERROR: model_*.pkl files not found.")
            return

        z_profile = np.linspace(-4, 50, 500)
        X_profile = np.column_stack([np.full(500, np.log10(p_val)), z_profile, z_profile**2])
        target_idx = np.abs(z_profile - z_val).argmin()
        actual_z = z_profile[target_idx]

        eta_area, eta_cex, eta_div = a_ratio, get_cex_efficiency(p_val, actual_z), get_divergence_efficiency(theta)

        out_str = f"SYSTEM STATE @ (P={p_val:.2f} mTorr, z={actual_z:.2f} cm)\n"
        out_str += f"CEX Survival Probability: {eta_cex*100:.1f}% (Mean Free Path: {6.23/p_val:.1f} cm)\n"
        out_str += "="*70 + "\n"

        for name, m_data in self.models.items():
            out_str += f"\n[{name}]\n"
            try:
                raw_thrust = predict_smart(m_data, X_profile)[target_idx]
                if np.isnan(raw_thrust):
                    out_str += "  [MATH ERROR - Derivative/Integration Failure]\n"
                    continue
                t_area = raw_thrust * eta_area
                t_cex  = t_area * eta_cex
                t_true = t_cex * eta_div
                
                out_str += f"  Raw ML 1D Thrust (Full Chamber Area)  : {raw_thrust:>7.2f} mN\n"
                out_str += f"  + Constriction Loss (Area Paradox)    : {t_area:>7.2f} mN\n"
                out_str += f"  + Collision Loss (Charge Exchange)    : {t_cex:>7.2f} mN\n"
                out_str += f"  + Divergence Loss ({theta:>4.1f}° Cosine)       : {t_true:>7.2f} mN  [FINAL OPERATIONAL THRUST]\n"
            except Exception: out_str += "  [SYSTEM ERROR - Pipeline Execution Failed]\n"

        self.text_out.delete(1.0, tk.END)
        self.text_out.insert(tk.END, out_str)

if __name__ == '__main__':
    root = tk.Tk()
    app = ThrusterGUI(root)
    root.mainloop()