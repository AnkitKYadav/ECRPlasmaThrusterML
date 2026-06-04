# ECRPlasmaThrusterML: Neural Architecture Search for Plasma Momentum Extraction

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-Complete-success.svg)

## 1. Project Overview
**ECRPlasmaThrusterML** is a rigorous Physics-Informed Machine Learning (PIML) framework designed to mathematically quantify the absolute limits of momentum extraction from 1D spatial plasma diagnostics in Compact Electron Cyclotron Resonance (CEPS) thrusters.

Calculating macroscopic thrust from 1D empirical Langmuir probe data ($n_e, T_e, V_p$) is bounded by severe limitations in spatial resolution and the absence of 2D magnetic topography. Standard analytical computations routinely violate mass conservation laws or violently amplify microscopic sensor noise via numerical derivatives. 

To systematically decouple physical momentum derivations from noise-polluted empirical matrices, this project deploys a **168-pipeline Neural Architecture Search (NAS)**. The engine evaluates six distinct physical paradigms against diverse algorithmic routing strategies, empirically proving the boundaries between theoretical plasma thermodynamics, geometric realities, and machine learning extrapolation capabilities.

---

## 2. The 6 Physical Paradigms (The Physics Engine)
The framework extracts momentum flux using six distinct mathematical baselines to evaluate empirical validity against theoretical limits.

1. **M1: Static Pressure Limit (Bohm)**
   * **Mechanism:** $F = n_e k_B T_e A$
   * **Analysis:** Calculates the static, isotropic thermal pressure. It establishes a mathematically safe lower-bound but theoretically underestimates directed kinetic momentum in the downstream plume as electrons cool.
2. **M2: Naive Kinetic (Continuity Violation)**
   * **Mechanism:** Tracks single-particle acceleration down the electrostatic potential drop ($\Delta V = V_{max} - V_p$). 
   * **Analysis:** Mathematically violates the Continuity Equation ($\dot{m} = \text{const}$). Multiplying extreme ballistic velocities by actual measured downstream densities (polluted by slow charge-exchange neutrals) manufactures massive "phantom mass," causing momentum vectors to explode.
3. **M3: Mass-Conserved Kinetic (Geometric Anchor, $z=0$)**
   * **Mechanism:** Strictly locks total mass flow ($\dot{m}$) at the physical thruster exit plane ($z=0$), calculating plume thrust strictly on this conserved mass.
   * **Analysis:** Exposes the **Magnetic Area Paradox**. By using the physical hardware area ($A_{chamber}$) instead of the magnetically constricted plasma area ($A_{plasma}$), it artificially inflates the mass flow baseline.
4. **M4: Dynamic Sonic Kinetic (Thermodynamic Anchor, $Mach=1$)**
   * **Mechanism:** An algorithmic search dynamically locates the true thermodynamic sonic boundary ($z_{sonic}$) where local $\text{Mach} \approx 1$, locking mass flow at this coordinate.
   * **Analysis:** The theoretical ground-truth for 1D data. However, the sonic boundary shifts erratically across pressures (e.g., from $z=8.0$ cm to $z=-3.0$ cm), rendering extrapolative prediction highly unstable.
5. **M5 & M6: Fluid Pressure Integration**
   * **Mechanism:** Evaluates ambipolar acceleration as a continuous fluid pressure gradient ($\int \nabla P_e dz$) anchored at either the dynamic sonic boundary (M5) or the geometric exit (M6).
   * **Analysis:** Mathematically toxic on raw empirical data. Numerical spatial derivatives ($\nabla P_e$) violently amplify microscopic sensor noise, destroying downstream predictive models.

---

## 3. The 168-Pipeline Neural Architecture Search (NAS)
To identify the optimal model topology capable of predicting thrust strictly from operational variables (Pressure $P$, Distance $z$), the NAS combinatorial space was defined by crossing **6 Physical Targets $\times$ 4 Information Routing Architectures $\times$ 4 Core Algorithmic Engines**.

### Information Routing Topologies
1. **Direct Prediction (Monolithic):** $(P, z) \rightarrow Thrust$. The black-box approach.
2. **Multi-Task Learning (Monolithic):** $(P, z) \rightarrow [n_e, T_e, V_p, Thrust]$. Parallel target prediction without causal linkage.
3. **Generative Physics Formula (Decoupled):** $(P, z) \rightarrow [n_e, T_e, V_p] \xrightarrow{Formula} Thrust$. Strict physical compliance, but highly susceptible to non-linear error propagation (the Derivative Trap).
4. **Generative Physics Cascade (Decoupled):** $(P, z) \rightarrow ML_1 \rightarrow [n_e, T_e, V_p] \rightarrow ML_2 \rightarrow Thrust$. Stage 2 functions as an algorithmic error corrector for generated intermediate thermodynamics.

### Algorithmic Engines
* **Linear Ridge Regression (LR):** Strict linear penalization.
* **Random Forest (RF):** Rigid step-function bagging ensemble.
* **Gradient Boosting (GBM):** Non-linear boosting sequential ensemble.
* **Multi-Layer Perceptron (MLP):** Universal function approximator (Dense Neural Network).

### The Empirical Verdict
The NAS executed Leave-One-Pressure-Out (LOPO) cross-validation, revealing:
* **The Derivative Trap:** Generative Formula routings driven by Tree-based models (RF, GBM) collapsed on fluid targets (M5, M6). The derivative of a generated step-function yields zeroes and infinities, causing the momentum vectors to violently self-destruct (e.g., $R^2 = -4.18$).
* **The Failure of Thermodynamic Anchors:** Machine Learning algorithms cannot reliably predict the shifting thermodynamic spatial anchors ($Mach=1$). Guessing the incorrect spatial anchor permanently shifts the calculated mass flow scalar, rendering dynamically anchored models (M4) entirely invalid for holdout data ($R^2 < 0$).
* **The Triumph of Linear Penalization:** In data-starved, highly noisy experimental regimes, algorithmic complexity must be brutally constrained. **Linear Ridge Regression applied to the Static Bohm approximation (M1)** emerged as the sole statistically viable predictive envelope ($R^2 = 0.5593$). It establishes the only mathematically stable, hallucination-proof envelope capable of generalizing across unseen operational boundaries.

---

## 4. Architecture-Aware Operational Optimization
Following the NAS, the highest-performing pipeline for each physical target was deployed to map the continuous operational domain via a **High-Resolution Grid Search**. 

By sweeping a $1000 \times 1000$ discrete matrix ($1,000,000$ queries) across the 2D operational space ($P, z$), the algorithm extracts the absolute global maxima without the risk of calculus-based Gradient Ascent becoming trapped on hallucinated false-local peaks.

The resulting heatmaps visually confirm how feeding an ML model flawed physics poisons the optimization outputs. Models violating fluid continuity hallucinated optimal operational zones deep inside the chamber ($z < 0$), whereas correctly penalized models mapped the true optimal acceleration zones downstream in the expansion plume.

---

## 5. Repository Structure

The framework is structurally decoupled into a 4-step execution pipeline.

```text
ECRPlasmaThrusterML/
│
├── data/
│   ├── 2 mT.xlsx
│   ├── 3mT.xlsx
│   ├── 5 mT.xlsx
│   ├── 75mT.xlsx
│   └── 1 mT.xlsx
│
├── parse_data.py       # Hexa-Pipeline Physics Extraction Engine
├── explore_data.py     # Exhaustive 2x3 Diagnostic Visualization Matrix
├── train_model.py      # The 168-Pipeline Neural Architecture Search (NAS)
├── optimize.py         # High-Resolution Generative Grid Search Mapping
├── run_all.py          # Master Execution Protocol
│
└── results/            # Auto-generated directory for output visualizations

---

## 6. Installation & Execution Protocol

### Prerequisites
Ensure Python 3.8+ is installed. The computational stack strictly requires standard scientific libraries.

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn openpyxl
```

### Execution
Run the master protocol to systematically extract physics, generate visual diagnostics, execute the 168-pipeline architecture search, and plot the global optimizations.

```bash
python run_all.py
```

### Output Interpretation
Upon completion, the `results/` directory will be populated with the full diagnostic autopsy of the 1D dataset.
* `profile_Thrust_comparison_all.png`: Exposes the phantom mass continuity violations.
* `correlation_comparison.png`: Maps the physical divergence between static thermal limits and electrostatic potential drops.
* `optimization_heatmap_comparison.png`: Visualizes the true vs. hallucinated operational boundaries across all 6 physical pipelines.