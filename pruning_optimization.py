"""
Article: Valorizing Urban Pruning Waste in Latin American Cities: A Stochastic System Dynamics Optimization Framework for Multi-Process Portfolio Allocation — Case Scenario from Bogotá
Authors: Samuel Bernal Neira, Francisco Javier Barón Benitez, Yvan David Hernández-Charpak, Catalina Ramírez Cajiao
Stochastic Optimization of Pruning Waste Allocation
Pruning Waste Management System Dynamics Model — Bogotá, Colombia
C40 Paper: Parametric Linear Policy Optimization

Scenario:
  S1 — Economic priority: maximize E[mean annual GP]

Author: generated for C40 paper
"""

import numpy as np
from scipy.optimize import minimize, differential_evolution
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════
#  1.  MODEL PARAMETERS  (exact values from Vensim .mdl)
# ══════════════════════════════════════════════════════════════════════
DT         = 0.25          # time step (years)
T_FINAL    = 5.0           # horizon (years)
STEPS      = int(T_FINAL / DT) + 1          # 21 periods (k = 0 … 20)
TIME_GRID  = np.linspace(0, T_FINAL, STEPS) # t = 0, 0.25, …, 5.00

# Waste inputs
NEW_TREE_MU  = 20610.0;  NEW_TREE_SD  = 824.0
NEW_TREE_MIN = 18000.0;  NEW_TREE_MAX = 23500.0
NEW_GRASS_MU = 43673.0;  NEW_GRASS_SD = 1867.0
NEW_GRASS_MIN= 37000.0;  NEW_GRASS_MAX= 50000.0

# Gas density for ton -> m3 conversion
GAS_DENSITY = 1.201       # kg/m3


def rn(lo, hi, mu, sd, rng):
    """Truncated Normal draw matching Vensim RANDOM NORMAL(lo,hi,mu,sd,seed)."""
    raw = rng.normal(mu, sd)
    return float(np.clip(raw, lo, hi))


def lognormal_price(mu0, slope, cv, t, rng):
    """Lognormal price: EXP(LN(mu(t)) - sigma²/2 + sigma*Z)  where Z~N(0,1) clipped."""
    mu_t  = mu0 + slope * t
    sigma = np.sqrt(np.log(1.0 + cv**2))
    Z     = float(np.clip(rng.normal(0, 1), -6, 6))
    return np.exp(np.log(mu_t) - 0.5*sigma**2 + sigma*Z)


# ══════════════════════════════════════════════════════════════════════
#  2.  SINGLE MONTE CARLO RUN
# ══════════════════════════════════════════════════════════════════════
def run_simulation(policy_params, rng, return_full=False):
    """
    Simulate the SD model for one stochastic run.

    policy_params: dict with keys
        'a1_0','a1_T' : Tree→Biochar  rate at t=0 and t=T
        'a2_0','a2_T' : Tree→Compost  rate at t=0 and t=T
        'b1_0','b1_T' : Grass→Biochar rate at t=0 and t=T
        'b2_0','b2_T' : Grass→Compost rate at t=0 and t=T
        (a3 and b3 determined residually to satisfy sum=1)

    Returns mean annual gross profit (USD/yr) across all periods.
    """
    # ── Unpack policy (linear interpolation over horizon) ──
    a1_0=policy_params['a1_0']; a1_T=policy_params['a1_T']
    a2_0=policy_params['a2_0']; a2_T=policy_params['a2_T']
    b1_0=policy_params['b1_0']; b1_T=policy_params['b1_T']
    b2_0=policy_params['b2_0']; b2_T=policy_params['b2_T']

    # ── State variables (stock levels, Euler integration) ──
    collected_tree  = 0.0
    collected_grass = 0.0
    biochar_plant   = 0.0
    compost_plant   = 0.0
    biodig_plant    = 0.0
    biochar_inv     = 0.0
    compost_inv     = 0.0
    humus_inv       = 0.0
    gas_inv         = 0.0   # m3

    annual_gp = []          # gross profit flow per period (USD/yr equivalent)
    full_record = [] if return_full else None

    for k, t in enumerate(TIME_GRID):

        # ── Linear policy: compute rates at time t ──
        frac = t / T_FINAL
        a1 = a1_0 + (a1_T - a1_0) * frac
        a2 = a2_0 + (a2_T - a2_0) * frac
        a3 = max(0.0, 1.0 - a1 - a2)           # residual; clamp
        # renormalise to enforce exactly =1
        s = a1 + a2 + a3
        a1 /= s; a2 /= s; a3 /= s

        b1 = b1_0 + (b1_T - b1_0) * frac
        b2 = b2_0 + (b2_T - b2_0) * frac
        b3 = max(0.0, 1.0 - b1 - b2)
        s = b1 + b2 + b3
        b1 /= s; b2 /= s; b3 /= s

        # ── Stochastic exogenous variables ──
        new_tree  = rn(NEW_TREE_MIN,  NEW_TREE_MAX,  NEW_TREE_MU,  NEW_TREE_SD,  rng)
        new_grass = rn(NEW_GRASS_MIN, NEW_GRASS_MAX, NEW_GRASS_MU, NEW_GRASS_SD, rng)

        biochar_prod_rate  = rn(0.15, 0.48, 0.30, 0.05, rng)
        compost_prod_rate  = rn(0.20, 0.55, 0.35, 0.06, rng)
        humus_prod_rate    = rn(0.08, 0.25, 0.15, 0.03, rng)
        gas_prod_rate      = rn(0.05, 0.25, 0.12, 0.025, rng)
        digestate_rate     = rn(0.45, 0.80, 0.62, 0.07,  rng)

        # Demands
        biochar_demand = max(300.0,
            (700.0 * np.exp(0.11*t)) * (1.0 + rn(-0.3, 0.3, 0.0, 0.1, rng)))
        compost_demand = rn(max(500000.0, 950000+37050*t-285000),
                            950000+37050*t+285000, 950000+37050*t, 95000, rng)
        humus_demand   = rn(max(50000.0,  95000+14250*t-36000),
                            95000+14250*t+36000,  95000+14250*t,  12000, rng)
        gas_demand     = max(500000.0,
                            800000 + 60000*t + rn(-240000, 240000, 0.0, 80000, rng))

        # Prices
        biochar_price = lognormal_price(131, 9,   0.25, t, rng)
        compost_price = lognormal_price(70,  2.5, 0.15, t, rng)
        humus_price   = lognormal_price(93,  4,   0.15, t, rng)
        gas_price     = rn(max(0.3, 0.7+0.04*t-0.24),
                           0.7+0.04*t+0.24, 0.7+0.04*t, 0.08, rng)

        # Costs
        biochar_cost = rn(max(20.0, 55+3*t-24), 55+3*t+24, 55+3*t, 8.0, rng)
        compost_cost = rn(max(10.0, 28+0.8*t-15), 28+0.8*t+15, 28+0.8*t, 5.0, rng)
        humus_incr_cost = rn(max(10.0, 25+1.2*t-12), 25+1.2*t+12, 25+1.2*t, 5.0, rng)
        gas_cost     = rn(max(0.05, 0.19+0.008*t-0.075),
                          0.19+0.008*t+0.075, 0.19+0.008*t, 0.025, rng)

        # ── Flows from stocks (using current stock levels) ──
        # Allocation flows
        tree_to_bc  = collected_tree  * a1
        tree_to_cp  = collected_tree  * a2
        tree_to_bd  = collected_tree  * a3
        grass_to_bc = collected_grass * b1
        grass_to_cp = collected_grass * b2
        grass_to_bd = collected_grass * b3

        # Biochar plant outputs
        produced_biochar_total = biochar_plant * biochar_prod_rate
        produced_biochar_sale  = produced_biochar_total * 0.7
        biochar_for_compost    = produced_biochar_total * 0.3
        biochar_residue        = (1.0 - biochar_prod_rate) * biochar_plant

        # Biodigestion outputs
        digestate        = biodig_plant * digestate_rate
        produced_gas_ton = biodig_plant * gas_prod_rate
        produced_gas_m3  = (produced_gas_ton * 1000.0) / GAS_DENSITY
        biodig_residue   = max(0.0, biodig_plant - digestate - produced_gas_ton)

        # Composting outputs
        produced_compost = compost_prod_rate  * compost_plant
        produced_humus   = humus_prod_rate    * compost_plant
        compost_waste    = (1.0 - compost_prod_rate) * compost_plant

        # ── Sales (MIN of demand and inventory) ──
        sold_biochar = min(biochar_demand, max(0.0, biochar_inv))
        sold_compost = min(compost_demand, max(0.0, compost_inv))
        sold_humus   = min(humus_demand,   max(0.0, humus_inv))
        sold_gas_m3  = min(gas_demand,     max(0.0, gas_inv))

        # ── Financial flows (USD/yr) ──
        rev_biochar = biochar_price * sold_biochar
        rev_compost = compost_price * sold_compost + humus_price * sold_humus
        rev_biodig  = gas_price     * sold_gas_m3

        cost_biochar = biochar_cost     * produced_biochar_sale
        cost_compost = (compost_cost    * produced_compost +
                        humus_incr_cost * produced_humus)
        cost_biodig  = gas_cost         * produced_gas_m3

        gp_period = (rev_biochar + rev_compost + rev_biodig -
                     cost_biochar - cost_compost - cost_biodig)
        annual_gp.append(gp_period)

        if return_full:
            full_record.append({
                't': t, 'gp': gp_period,
                'gp_biochar':  rev_biochar - cost_biochar,
                'gp_compost':  rev_compost - cost_compost,
                'gp_biodig':   rev_biodig  - cost_biodig,
                'rev_biochar': rev_biochar, 'rev_compost': rev_compost,
                'rev_biodig': rev_biodig,
                'cost_biochar': cost_biochar, 'cost_compost': cost_compost,
                'cost_biodig': cost_biodig,
                'sold_biochar': sold_biochar, 'sold_compost': sold_compost,
                'sold_gas_m3': sold_gas_m3,
                'a1': a1, 'a2': a2, 'a3': a3,
                'b1': b1, 'b2': b2, 'b3': b3,
            })

        # ── Euler integration: update stocks ──
        collected_tree  += (new_tree  - tree_to_bc  - tree_to_cp  - tree_to_bd)  * DT
        collected_grass += (new_grass - grass_to_bc - grass_to_cp - grass_to_bd) * DT
        biochar_plant   += (tree_to_bc + grass_to_bc
                            - biochar_residue - produced_biochar_total) * DT
        compost_plant   += (tree_to_cp + grass_to_cp + biochar_for_compost + digestate
                            - produced_compost - produced_humus - compost_waste) * DT
        biodig_plant    += (tree_to_bd + grass_to_bd
                            - biodig_residue - digestate - produced_gas_ton) * DT
        biochar_inv     += (produced_biochar_sale - sold_biochar) * DT
        compost_inv     += (produced_compost      - sold_compost) * DT
        humus_inv       += (produced_humus        - sold_humus)   * DT
        gas_inv         += (produced_gas_m3       - sold_gas_m3)  * DT

        # Clamp stocks to non-negative
        collected_tree  = max(0.0, collected_tree)
        collected_grass = max(0.0, collected_grass)
        biochar_plant   = max(0.0, biochar_plant)
        compost_plant   = max(0.0, compost_plant)
        biodig_plant    = max(0.0, biodig_plant)
        biochar_inv     = max(0.0, biochar_inv)
        compost_inv     = max(0.0, compost_inv)
        humus_inv       = max(0.0, humus_inv)
        gas_inv         = max(0.0, gas_inv)

    if return_full:
        return np.mean(annual_gp), full_record
    return np.mean(annual_gp)


# ══════════════════════════════════════════════════════════════════════
#  3.  MONTE CARLO ESTIMATOR
# ══════════════════════════════════════════════════════════════════════
def estimate_objective(policy_params, N=80, seed=None):
    """Returns negative E[mean annual GP] (for minimisation) — S1 only."""
    rng = np.random.default_rng(seed)
    gp_runs = np.array([run_simulation(policy_params, rng) for _ in range(N)])
    return -np.mean(gp_runs)


# ══════════════════════════════════════════════════════════════════════
#  4.  PARAMETER ENCODING / DECODING
#      8 free params: [a1_0, a1_T, a2_0, a2_T, b1_0, b1_T, b2_0, b2_T]
#      Constraints enforced by clamping and renormalisation inside run_simulation
# ══════════════════════════════════════════════════════════════════════
def params_from_vector(x):
    return {
        'a1_0': x[0], 'a1_T': x[1],
        'a2_0': x[2], 'a2_T': x[3],
        'b1_0': x[4], 'b1_T': x[5],
        'b2_0': x[6], 'b2_T': x[7],
    }

# Bounds: each rate in [0.02, 0.96] — avoids degenerate all-zero allocations
BOUNDS = [(0.02, 0.96)] * 8

# Baseline (current model values, fixed rates)
X0_BASELINE = [0.60, 0.60,   # a1: tree→biochar
               0.30, 0.30,   # a2: tree→compost
               0.10, 0.10,   # b1: grass→biochar
               0.60, 0.60]   # b2: grass→compost


# ══════════════════════════════════════════════════════════════════════
#  5.  OPTIMISATION  (Differential Evolution for global search)
# ══════════════════════════════════════════════════════════════════════
def optimise_scenario(N_mc=300, seed=42, maxiter=80, popsize=12, verbose=True):
    """
    Global optimisation via Differential Evolution for S1 (economic priority).
    Returns (best_params_dict, best_objective_value, result_object)
    """
    call_count = [0]

    def objective(x):
        call_count[0] += 1
        pp = params_from_vector(x)
        val = estimate_objective(pp, N=N_mc, seed=seed+call_count[0])
        if verbose and call_count[0] % 50 == 0:
            print(f"  [S1] eval {call_count[0]:4d}  obj={val:,.0f}")
        return val

    print(f"\n{'='*60}")
    print(f"  Optimising scenario S1 — Economic priority")
    print(f"  N_mc={N_mc}  maxiter={maxiter}  popsize={popsize}")
    print(f"{'='*60}")

    result = differential_evolution(
        objective,
        bounds=BOUNDS,
        seed=seed,
        maxiter=maxiter,
        popsize=popsize,
        tol=0.01,
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=True,
        workers=1,
        init='latinhypercube',
        callback=lambda xk, convergence: print(
            f"  convergence={convergence:.4f}") if convergence > 0.8 else None
    )

    best_params = params_from_vector(result.x)
    print(f"\n  RESULT: E[mean annual GP] = ${-result.fun:,.0f} USD/yr")
    print(f"  Evaluations: {result.nfev}")
    return best_params, -result.fun, result


# ══════════════════════════════════════════════════════════════════════
#  6.  ANALYSIS UTILITIES
# ══════════════════════════════════════════════════════════════════════
def full_monte_carlo(policy_params, N=200, seed=0):
    """
    Run N simulations and return distribution statistics.
    """
    rng = np.random.default_rng(seed)
    gp_runs = np.array([run_simulation(policy_params, rng) for _ in range(N)])
    return {
        'mean':   np.mean(gp_runs),
        'std':    np.std(gp_runs),
        'p5':     np.percentile(gp_runs, 5),
        'p25':    np.percentile(gp_runs, 25),
        'median': np.median(gp_runs),
        'p75':    np.percentile(gp_runs, 75),
        'p95':    np.percentile(gp_runs, 95),
        'prob_positive': np.mean(gp_runs > 0),
        'samples': gp_runs,
    }


def print_policy(label, params):
    a3_0 = max(0, 1 - params['a1_0'] - params['a2_0'])
    a3_T = max(0, 1 - params['a1_T'] - params['a2_T'])
    b3_0 = max(0, 1 - params['b1_0'] - params['b2_0'])
    b3_T = max(0, 1 - params['b1_T'] - params['b2_T'])
    print(f"\n  ── {label} ──")
    print(f"  {'Rate':<30} {'t=0':>8} {'t=5':>8}")
    print(f"  {'-'*46}")
    print(f"  {'Tree → Biochar':<30} {params['a1_0']:>8.3f} {params['a1_T']:>8.3f}")
    print(f"  {'Tree → Compost':<30} {params['a2_0']:>8.3f} {params['a2_T']:>8.3f}")
    print(f"  {'Tree → Biodigestion':<30} {a3_0:>8.3f} {a3_T:>8.3f}")
    print(f"  {'Grass → Biochar':<30} {params['b1_0']:>8.3f} {params['b1_T']:>8.3f}")
    print(f"  {'Grass → Compost':<30} {params['b2_0']:>8.3f} {params['b2_T']:>8.3f}")
    print(f"  {'Grass → Biodigestion':<30} {b3_0:>8.3f} {b3_T:>8.3f}")


# ══════════════════════════════════════════════════════════════════════
#  7.  DETAILED ANALYSIS FUNCTIONS
# ══════════════════════════════════════════════════════════════════════
def save_rates_table(policy_params):
    """
    Compute deterministic allocation rates for all 21 time periods
    (t = 0.00, 0.25, …, 5.00), print a formatted table, and save to
    optimal_rates_by_period.csv.
    """
    import csv
    header = ['Period', 't',
              'Tree_to_Biochar_Rate', 'Tree_to_Compost_Rate', 'Tree_to_Biodigestion_Rate',
              'Grass_to_Biochar_Rate', 'Grass_to_Compost_Rate', 'Grass_to_Biodigestion_Rate']

    rows = []
    for k, t in enumerate(TIME_GRID):
        frac = t / T_FINAL
        a1 = policy_params['a1_0'] + (policy_params['a1_T'] - policy_params['a1_0']) * frac
        a2 = policy_params['a2_0'] + (policy_params['a2_T'] - policy_params['a2_0']) * frac
        a3 = max(0.0, 1.0 - a1 - a2)
        s = a1 + a2 + a3; a1 /= s; a2 /= s; a3 /= s

        b1 = policy_params['b1_0'] + (policy_params['b1_T'] - policy_params['b1_0']) * frac
        b2 = policy_params['b2_0'] + (policy_params['b2_T'] - policy_params['b2_0']) * frac
        b3 = max(0.0, 1.0 - b1 - b2)
        s = b1 + b2 + b3; b1 /= s; b2 /= s; b3 /= s

        rows.append([k + 1, round(t, 2), a1, a2, a3, b1, b2, b3])

    # Print table
    col_w = [8, 6, 24, 24, 27, 23, 24, 27]
    print(f"\n{'─'*168}")
    print(f"  {'Period':>8}  {'t':>6}  "
          f"{'Tree_to_Biochar_Rate':>24}  {'Tree_to_Compost_Rate':>24}  "
          f"{'Tree_to_Biodigestion_Rate':>27}  "
          f"{'Grass_to_Biochar_Rate':>23}  {'Grass_to_Compost_Rate':>24}  "
          f"{'Grass_to_Biodigestion_Rate':>27}")
    print(f"{'─'*168}")
    for r in rows:
        print(f"  {r[0]:>8}  {r[1]:>6.2f}  "
              f"{r[2]:>24.6f}  {r[3]:>24.6f}  {r[4]:>27.6f}  "
              f"{r[5]:>23.6f}  {r[6]:>24.6f}  {r[7]:>27.6f}")
    print(f"{'─'*168}")

    with open('optimal_rates_by_period.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in rows:
            writer.writerow([r[0], r[1]] + [f"{v:.8f}" for v in r[2:]])
    print("  Saved optimal_rates_by_period.csv")


def save_gp_table(policy_params, N=200, seed=0, outfile='gp_by_period.csv'):
    """
    Run N Monte Carlo simulations with full per-period tracking and save
    GP_Biochar, GP_Composting, GP_Biodigestion, GP_General for each period
    across all runs to outfile.  Includes 21 periods (k=0..20).

    Year assignment uses ceiling convention so that year 5 aggregates
    periods k=17..20 (t=4.25, 4.50, 4.75, 5.00):
        t in (0, 1] → year 1 … t in (4, 5] → year 5; t=0 → year 1.
    """
    import csv
    rng = np.random.default_rng(seed)
    csv_rows = []
    for run_id in range(N):
        _, records = run_simulation(policy_params, rng, return_full=True)
        for k, rec in enumerate(records):
            t = rec['t']
            # ceiling convention: t=0 → 1, t=0.25..1.0 → 1, t=1.25..2.0 → 2, …
            year = max(1, int(np.ceil(round(t, 10))))
            csv_rows.append([
                run_id, k + 1, round(t, 2), year,
                rec['gp_biochar'], rec['gp_compost'],
                rec['gp_biodig'],  rec['gp'],
            ])

    header = ['run_id', 'Period', 't', 'year',
              'GP_Biochar', 'GP_Composting', 'GP_Biodigestion', 'GP_General']
    with open(outfile, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in csv_rows:
            writer.writerow(r[:4] + [f"{v:.4f}" for v in r[4:]])
    print(f"  Saved {outfile}  ({N} runs × {STEPS} periods = {len(csv_rows)} rows)")


def save_vensim_lookups(policy_params, baseline_mean, optimal_mean):
    """
    Write Vensim WITH LOOKUP table syntax for all 6 allocation rates,
    covering the 21 time points t = 0.00, 0.25, …, 5.00.
    Saved to vensim_lookup_formulas.txt.
    """
    # Compute rates at each of the 21 time points
    rate_series = {k: [] for k in ('a1', 'a2', 'a3', 'b1', 'b2', 'b3')}
    for t in TIME_GRID:
        frac = t / T_FINAL
        a1 = policy_params['a1_0'] + (policy_params['a1_T'] - policy_params['a1_0']) * frac
        a2 = policy_params['a2_0'] + (policy_params['a2_T'] - policy_params['a2_0']) * frac
        a3 = max(0.0, 1.0 - a1 - a2)
        s = a1 + a2 + a3; a1 /= s; a2 /= s; a3 /= s
        b1 = policy_params['b1_0'] + (policy_params['b1_T'] - policy_params['b1_0']) * frac
        b2 = policy_params['b2_0'] + (policy_params['b2_T'] - policy_params['b2_0']) * frac
        b3 = max(0.0, 1.0 - b1 - b2)
        s = b1 + b2 + b3; b1 /= s; b2 /= s; b3 /= s
        for k, v in zip(('a1','a2','a3','b1','b2','b3'), (a1,a2,a3,b1,b2,b3)):
            rate_series[k].append(v)

    var_defs = [
        ('Tree to Biochar Rate',       'a1'),
        ('Tree to Compost Rate',       'a2'),
        ('Tree to Biodigestion Rate',  'a3'),
        ('Grass To Biochar Rate',      'b1'),
        ('Grass to Compost Rate',      'b2'),
        ('Grass to Biodigestion Rate', 'b3'),
    ]
    PER_LINE = 4

    out = []
    out.append('{ ═══════════════════════════════════════════════════════════ }')
    out.append('{ Vensim WITH LOOKUP formulas — S1 Optimal Policy             }')
    out.append('{ Source: Differential Evolution optimisation (C40 paper)     }')
    out.append(f'{{ Baseline E[GP]: ${baseline_mean:>12,.0f} USD/yr               }}')
    out.append(f'{{ Optimal  E[GP]: ${optimal_mean:>12,.0f} USD/yr               }}')
    out.append(f'{{ Time grid: {STEPS} periods, t = 0.00 to {T_FINAL:.2f}, step = {DT}      }}')
    out.append('{ ═══════════════════════════════════════════════════════════ }')
    out.append('')

    for vname, key in var_defs:
        vals = rate_series[key]
        pairs = [f'({TIME_GRID[i]:.2f}, {vals[i]:.4f})' for i in range(STEPS)]

        chunks = [pairs[i:i+PER_LINE] for i in range(0, STEPS, PER_LINE)]
        out.append(f'{vname} = WITH LOOKUP (Time,')
        out.append('    ([(0,0)-(5,1)],')
        for idx, chunk in enumerate(chunks):
            is_last = (idx == len(chunks) - 1)
            line = '    ' + ','.join(chunk)
            out.append(line + '))' if is_last else line + ',')
        out.append('')   # blank separator between variables

    with open('vensim_lookup_formulas.txt', 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(out))
    print("  Saved vensim_lookup_formulas.txt")


# ══════════════════════════════════════════════════════════════════════
#  8.  MAIN: RUN S1 SCENARIO
# ══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import json, time

    N_MC      = 300   # Monte Carlo runs per evaluation (production setting)
    MAX_ITER  = 15    # DE generations  → (15+1)×4×8 = 512 evaluations
    POP_SIZE  = 4     # DE population per dimension

    # ── Baseline evaluation ──
    print("\n" + "="*60)
    print("  BASELINE EVALUATION (current model rates)")
    print("="*60)
    baseline_params = params_from_vector(X0_BASELINE)
    baseline_stats = full_monte_carlo(baseline_params, N=200, seed=99)
    print_policy("Baseline", baseline_params)
    print(f"\n  E[mean annual GP] = ${baseline_stats['mean']:>12,.0f} USD/yr")
    print(f"  Std dev           = ${baseline_stats['std']:>12,.0f} USD/yr")
    print(f"  5th percentile    = ${baseline_stats['p5']:>12,.0f} USD/yr")
    print(f"  95th percentile   = ${baseline_stats['p95']:>12,.0f} USD/yr")
    print(f"  P(GP > 0)         = {baseline_stats['prob_positive']*100:>11.1f}%")

    results = {'baseline': {
        'params': baseline_params,
        'stats': {k: float(v) for k, v in baseline_stats.items() if k != 'samples'}
    }}

    # ── Optimise S1 ──
    t0 = time.time()
    best_params, best_mean, res = optimise_scenario(
        N_mc=N_MC, seed=42,
        maxiter=MAX_ITER, popsize=POP_SIZE, verbose=True)

    # Full MC on best solution
    stats = full_monte_carlo(best_params, N=200, seed=0)
    elapsed = time.time() - t0

    print_policy("Optimal S1", best_params)
    print(f"\n  E[mean annual GP] = ${stats['mean']:>12,.0f} USD/yr")
    print(f"  Std dev           = ${stats['std']:>12,.0f} USD/yr")
    print(f"  5th percentile    = ${stats['p5']:>12,.0f} USD/yr")
    print(f"  95th percentile   = ${stats['p95']:>12,.0f} USD/yr")
    print(f"  P(GP > 0)         = {stats['prob_positive']*100:>11.1f}%")
    print(f"  Improvement vs baseline: "
          f"{(stats['mean']-baseline_stats['mean'])/abs(baseline_stats['mean'])*100:+.1f}%")
    print(f"  Elapsed: {elapsed:.0f}s")

    results['S1'] = {
        'params': best_params,
        'stats': {k: float(v) for k, v in stats.items() if k != 'samples'},
        'samples': stats['samples'].tolist()
    }

    # ── Per-period analysis ──
    print("\n" + "="*60)
    print("  PER-PERIOD RATES TABLE (optimal S1 policy, deterministic)")
    print("="*60)
    save_rates_table(best_params)

    print("\n" + "="*60)
    print("  GP BREAKDOWN BY PERIOD (200 Monte Carlo runs)")
    print("="*60)
    save_gp_table(best_params, N=200, seed=0)

    print("\n" + "="*60)
    print("  VENSIM LOOKUP FORMULAS")
    print("="*60)
    save_vensim_lookups(best_params,
                        baseline_mean=baseline_stats['mean'],
                        optimal_mean=stats['mean'])

    # ── Save results ──
    with open('optimization_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print("\n\nResults saved to optimization_results.json")
    print("Run plot_results.py to generate figures.")

    print("\n" + "="*60)
    print("  VERIFICATION SUMMARY")
    print("="*60)
    print(f"  TOTAL_TON (NEW_TREE_MU + NEW_GRASS_MU) = {NEW_TREE_MU + NEW_GRASS_MU:,.0f} t/yr")
    print(f"  First Iteration E[mean annual GP]       = ${baseline_stats['mean']:>12,.0f} USD/yr")
    print(f"  Optimal S1      E[mean annual GP]       = ${stats['mean']:>12,.0f} USD/yr")
    print(f"                  Std dev                 = ${stats['std']:>12,.0f} USD/yr")
    print(f"                  5th percentile          = ${stats['p5']:>12,.0f} USD/yr")
    print(f"                  95th percentile         = ${stats['p95']:>12,.0f} USD/yr")
    print(f"                  P(GP > 0)               = {stats['prob_positive']*100:>11.1f}%")
