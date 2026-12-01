# Valorizing Urban Pruning Waste in Latin American Cities

Code, models and supplementary material for the article:

**Valorizing Urban Pruning Waste in Latin American Cities: A Stochastic System Dynamics Optimization Framework for Multi-Process Portfolio Allocation — Case Scenario from Bogotá**
*Journal of City Climate Policy and Economy* (JCCPE-2026-0025)

**Authors:** Samuel Bernal Neira, Francisco Javier Barón Benitez, Yvan David Hernández-Charpak, Catalina Ramírez Cajiao

## Overview
The study applies a three-stage methodology:
1. **Biomass estimation:** annual pruning waste estimated with Google Earth Engine (Sentinel-2, NDVI stratification) for Bogotá, Santiago, São Paulo, Buenos Aires and Quito.
2. **Stochastic System Dynamics model (Vensim):** a normative model for Bogotá with three valorization processes (pyrolysis/biochar, composting and anaerobic biodigestion) and stochastic exogenous variables.
3. **Stochastic optimization:** Differential Evolution with Monte Carlo simulation to find the allocation policy that maximizes expected mean annual gross profit over five years.

## Repository contents

| File | Description |
|---|---|
| `Suplementary Material A.xlsx` | Pruning waste estimation results (GEE) |
| `Suplementary Material B SD Variables.xlsx` | System Dynamics model variables, equations and units |
| `Supplementary Material C.docx` | Optimization problem formulation and Status Quo estimation |
| `Suplementary Material D.1.mdl` | Iteration 1 Vensim model (trial allocation policy) |
| `Suplementary Material D.2 .mdl` | Optimized Vensim model (optimal allocation policy) |
| `pruning_optimization.py` | Python implementation of the SD model with Differential Evolution + Monte Carlo optimization |
| `plot_results.py` | Script to generate the figures from the optimization results |
| `optimal_rates_by_period.csv` | Optimal allocation rates per period (tree and grass waste to each process) |
| `gp_by_period.csv` | Gross profit per period from the Monte Carlo runs (optimal policy) |
| `gp_by_period_first_iteration.csv` | Gross profit per period for the first iteration |

## Requirements
- **Vensim** (PLE or higher) to open the `.mdl` files. Stochastic runs require Vensim with Monte Carlo/sensitivity support.
- **Python 3.9+** with `numpy`, `scipy`, `pandas` and `matplotlib`:
  ```
  pip install numpy scipy pandas matplotlib
  ```

## Usage
```
python pruning_optimization.py   # runs the optimization
python plot_results.py           # generates figures
```

## Citation
If you use this material, please cite the article above.

## License
Released under the MIT License (see `LICENSE`).
