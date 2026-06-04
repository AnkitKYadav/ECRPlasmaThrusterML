"""
parse_data.py — Hexa-Pipeline Physics Extraction
1. M1: Static Pressure (Bohm)
2. M2: Naive Kinetic (Continuity Violation)
3. M3: Mass-Conserved Kinetic (Geometric Anchor: z=0)
4. M4: Dynamic Sonic Kinetic (Thermodynamic Anchor: Mach=1)
5. M5: Dynamic Fluid Integration (Starts from Mach=1)
6. M6: Mass-Conserved Fluid Integration (Starts from z=0)
"""

import numpy as np
import pandas as pd
import os
try:
    from scipy.integrate import cumulative_trapezoid as cumtrapz
except ImportError:
    from scipy.integrate import cumtrapz

e_C = 1.6e-19
M_Ar = 6.68e-26
Area = np.pi * (0.0735)**2

FILES = {
    0.20: 'data/2 mT.xlsx', 0.30: 'data/3mT.xlsx',
    0.50: 'data/5 mT.xlsx', 0.75: 'data/75mT.xlsx', 1.00: 'data/1 mT.xlsx',
}

def parse_xlsx(filepath: str, pressure_mTorr: float) -> pd.DataFrame:
    df_raw = pd.read_excel(filepath, header=None)
    start_row, z_col = None, None
    for i in range(len(df_raw)):
        for j in range(len(df_raw.iloc[i])):
            val = df_raw.iloc[i, j]
            if isinstance(val, (int, float)) and not pd.isna(val) and -10.0 <= val <= 5.0:
                start_row, z_col = i, j
                break
        if start_row is not None: break

    block = df_raw.iloc[start_row:, z_col: z_col + 6].copy()
    block.columns = ['z_cm', 'ne_e11', 'nw_e8', 'Te_eV', 'Tw_eV', 'Vp_eV']
    block = block.replace({'--': np.nan, '': np.nan}).apply(pd.to_numeric, errors='coerce')
    block = block.dropna(subset=['z_cm']).sort_values('z_cm').reset_index(drop=True)
    block['pressure_mTorr'] = pressure_mTorr
    return block

def compute_physics(df: pd.DataFrame) -> pd.DataFrame:
    p_val = df['pressure_mTorr'].iloc[0]
    df['ne_SI'] = df['ne_e11'] * 1e17
    df['Te_J'] = df['Te_eV'] * e_C
    df['P_e'] = df['ne_SI'] * df['Te_J']

    # M1 & M2
    df['c_s'] = np.sqrt(df['Te_J'] / M_Ar)
    df['Thrust_Bohm_mN'] = (df['P_e'] * Area) * 1e3
    V_max = df['Vp_eV'].max()
    df['V_drop_naive'] = (V_max - df['Vp_eV']).clip(lower=0)
    v_ion_n = np.sqrt((df['Te_J'] + 2.0 * e_C * df['V_drop_naive']) / M_Ar)
    df['Thrust_Kinetic_Naive_mN'] = (df['ne_SI'] * M_Ar * (v_ion_n**2) * Area) * 1e3

    # M3 & M6 (Geometric Anchor: z=0)
    df['Thrust_MassConserved_mN'] = np.nan
    df['Thrust_Fluid_z0_mN'] = np.nan
    idx_0 = (df['z_cm'] - 0.0).abs().idxmin()
    z_0, ne_0, Te_0, Vp_0, Pe_0 = df.loc[idx_0, ['z_cm', 'ne_SI', 'Te_J', 'Vp_eV', 'P_e']]
    
    print(f"\n[{p_val:.2f} mTorr] M3/M6 Geometric Anchor  : z = {z_0:>5.2f} cm | ne = {ne_0:.2e} m^-3 | Te = {Te_0/e_C:.2f} eV")

    cs_0 = np.sqrt(Te_0 / M_Ar)
    mdot_0 = ne_0 * M_Ar * cs_0 * Area
    mask_0 = df['z_cm'] >= z_0
    
    V_drop_0 = (Vp_0 - df.loc[mask_0, 'Vp_eV']).clip(lower=0)
    v_ex_0 = np.sqrt((cs_0**2) + (2.0 * e_C * V_drop_0) / M_Ar)
    df.loc[mask_0, 'Thrust_MassConserved_mN'] = (mdot_0 * v_ex_0) * 1e3
    
    df['dP_dz'] = np.gradient(df['P_e'], df['z_cm'] * 0.01)
    df_plume_0 = df[mask_0].copy()
    add_thrust_0 = cumtrapz(-Area * df_plume_0['dP_dz'], df_plume_0['z_cm'] * 0.01, initial=0)
    df.loc[mask_0, 'Thrust_Fluid_z0_mN'] = (Pe_0 * Area + add_thrust_0) * 1e3

    # M4 & M5 (Thermodynamic Anchor: Mach=1)
    df['Thrust_DynamicSonic_mN'] = np.nan  
    df['Thrust_Fluid_Dyn_mN'] = np.nan
    df['Mach'] = np.sqrt(2.0 * e_C * df['V_drop_naive'] / M_Ar) / df['c_s']
    search = df[df['z_cm'] > -3.5]
    
    if not search.empty:
        idx_s = (search['Mach'] - 1.0).abs().idxmin()
        z_s, ne_s, Te_s, Vp_s, Pe_s, M_s = df.loc[idx_s, ['z_cm', 'ne_SI', 'Te_J', 'Vp_eV', 'P_e', 'Mach']]
        print(f"[{p_val:.2f} mTorr] M4/M5 Thermodynamic Anchor: z = {z_s:>5.2f} cm | ne = {ne_s:.2e} m^-3 | Te = {Te_s/e_C:.2f} eV | Local Mach = {M_s:.3f}")
        
        cs_s = np.sqrt(Te_s / M_Ar)
        mdot_s = ne_s * M_Ar * cs_s * Area
        mask_s = df['z_cm'] >= z_s
        
        V_drop_s = (Vp_s - df.loc[mask_s, 'Vp_eV']).clip(lower=0)
        v_ex_s = np.sqrt((cs_s**2) + (2.0 * e_C * V_drop_s) / M_Ar)
        df.loc[mask_s, 'Thrust_DynamicSonic_mN'] = (mdot_s * v_ex_s) * 1e3

        df_plume_s = df[mask_s].copy()
        add_thrust_s = cumtrapz(-Area * df_plume_s['dP_dz'], df_plume_s['z_cm'] * 0.01, initial=0)
        df.loc[mask_s, 'Thrust_Fluid_Dyn_mN'] = (Pe_s * Area + add_thrust_s) * 1e3

    df['pressure_group'] = df['pressure_mTorr'].map({0.2:0, 0.3:1, 0.5:2, 0.75:3, 1.0:4})
    return df

def main():
    os.makedirs('results', exist_ok=True)
    all_frames = []
    print("Extracting 6 Physical Ground Truths...")
    for p, path in FILES.items():
        try:
            all_frames.append(compute_physics(parse_xlsx(path, p)))
        except Exception as e:
            print(f"Failed {p} mT: {e}")
    pd.concat(all_frames, ignore_index=True).to_csv('dataset.csv', index=False)
    print("\n✓ dataset.csv generated.")

if __name__ == '__main__':
    main()