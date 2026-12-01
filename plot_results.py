"""
Article: Valorizing Urban Pruning Waste in Latin American Cities: A Stochastic System Dynamics Optimization Framework for Multi-Process Portfolio Allocation — Case Scenario from Bogotá
Authors: Samuel Bernal Neira, Francisco Javier Barón Benitez, Yvan David Hernández-Charpak, Catalina Ramírez Cajiao
Visualisation for C40 paper:
  Fig A — Mean Annual GP_General (USD) per year — S1 optimal policy
  Fig B — Mean Annual GP by process per year with uncertainty bands
  Fig C — Material & financial flow diagram at t=0 (S1 optimal policy)
"""

import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import json, os, csv

from pruning_optimization import (
    full_monte_carlo, params_from_vector,
    X0_BASELINE, NEW_TREE_MU, NEW_GRASS_MU, GAS_DENSITY,
    T_FINAL,
)

plt.rcParams.update({
    'font.family':     'DejaVu Sans',
    'font.size':       10,
    'axes.labelsize':  11,
    'axes.titlesize':  12,
    'legend.fontsize': 9,
    'figure.dpi':      150,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
})

YEARS       = [1, 2, 3, 4, 5]
YEAR_LABELS = [f'Year {y}' for y in YEARS]

# Process colour scheme (shared across Fig B and Fig C)
COL_BC  = '#888780'   # Biochar    — grey
COL_CP  = '#3B6D11'   # Composting — green
COL_BD  = '#0F6E56'   # Biodig     — teal

# ── Status quo: isolated tariff-accounting gross profit for collection,
# transport and final disposal of urban pruning waste at Doña Juana landfill.
# Base 10.08 USD/t from CRA 720/2015 tariff methodology, Área Limpia D.C. 2026
# reference tariffs, SSPD 2020 cost structure (70.87% of CRT). Five-year nominal
# path uses Banco de la República 2026 inflation projection.
SQ_BASE_PER_TONNE = 10.08                         # USD/t, year 1 (base scenario)
SQ_INFL = [0.064, 0.040, 0.035, 0.030, 0.030]    # YoY inflation path, years 1..5


def status_quo_trajectory(scenario='base'):
    """
    Returns list of 5 annual gross-profit-per-tonne values (USD/t) for the
    status quo, under three cost scenarios:
      'base'      : revenue and R&T cost grow at the same inflation rate
                    (margin per tonne constant in real terms → grows nominally).
      'cost_push' : real R&T cost grows 1 percentage point per year ABOVE
                    recognized revenue (margin compresses).
      'efficiency': real R&T cost grows 1 percentage point per year BELOW
                    recognized revenue (margin expands).
    Year 1 = SQ_BASE_PER_TONNE for all scenarios; years 2..5 compound.
    """
    vals = [SQ_BASE_PER_TONNE]
    for n in range(1, 5):
        if scenario == 'base':
            g = SQ_INFL[n]
        elif scenario == 'cost_push':
            g = SQ_INFL[n] - 0.01
        elif scenario == 'efficiency':
            g = SQ_INFL[n] + 0.01
        vals.append(vals[-1] * (1 + g))
    return vals


TOTAL_TON = NEW_TREE_MU + NEW_GRASS_MU   # 64 283 t/yr — model net inputs


# ═══════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════
def load_data():
    """Load optimization_results.json and gp_by_period.csv."""
    results_path = 'optimization_results.json'
    gp_path      = 'gp_by_period.csv'

    if not os.path.exists(results_path):
        raise FileNotFoundError(
            f"'{results_path}' not found. Run pruning_optimization.py first.")
    if not os.path.exists(gp_path):
        raise FileNotFoundError(
            f"'{gp_path}' not found. Run pruning_optimization.py first.")

    with open(results_path) as f:
        results = json.load(f)

    gp_rows = []
    with open(gp_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            gp_rows.append({
                'run_id':          int(row['run_id']),
                'year':            int(row['year']),
                'GP_Biochar':      float(row['GP_Biochar']),
                'GP_Composting':   float(row['GP_Composting']),
                'GP_Biodigestion': float(row['GP_Biodigestion']),
                'GP_General':      float(row['GP_General']),
            })

    return results, gp_rows


def aggregate_by_year(gp_rows, n_runs=200):
    """
    For each run × year, average the quarterly GP values within that year.
    Returns arrays of shape (n_runs, 5) for each GP variable.
    Year boundaries follow the ceiling convention used in pruning_optimization:
      Year 1: k=0..4  (t=0.00..1.00),  Years 2-5: 4 periods each.
    """
    gp_general    = np.zeros((n_runs, 5))
    gp_biochar    = np.zeros((n_runs, 5))
    gp_composting = np.zeros((n_runs, 5))
    gp_biodig     = np.zeros((n_runs, 5))
    count         = np.zeros((n_runs, 5), dtype=int)

    for row in gp_rows:
        r = row['run_id']
        y = row['year'] - 1    # 0-indexed
        if 0 <= y < 5:
            gp_general[r, y]    += row['GP_General']
            gp_biochar[r, y]    += row['GP_Biochar']
            gp_composting[r, y] += row['GP_Composting']
            gp_biodig[r, y]     += row['GP_Biodigestion']
            count[r, y]         += 1

    with np.errstate(invalid='ignore'):
        gp_general    = np.where(count > 0, gp_general    / count, 0.0)
        gp_biochar    = np.where(count > 0, gp_biochar    / count, 0.0)
        gp_composting = np.where(count > 0, gp_composting / count, 0.0)
        gp_biodig     = np.where(count > 0, gp_biodig     / count, 0.0)

    return gp_general, gp_biochar, gp_composting, gp_biodig


# ═══════════════════════════════════════════════════════════════════
#  FIG A — Mean Annual GP_General per year (S1 optimal)
# ═══════════════════════════════════════════════════════════════════
def fig_A_gp_general_by_year(gp_general, baseline_mean_gp):
    """
    Bar chart: mean annual GP_General per year, error bars = 5th–95th pct.
    Horizontal dashed red line at baseline mean GP.
    """
    means   = np.mean(gp_general, axis=0)
    p5s     = np.percentile(gp_general, 5,  axis=0)
    p95s    = np.percentile(gp_general, 95, axis=0)
    yerr_lo = means - p5s
    yerr_hi = p95s - means

    x     = np.arange(len(YEARS))
    bar_w = 0.5

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(x, means, width=bar_w, color='#185FA5',
           label='S1 optimal — mean GP', zorder=3,
           edgecolor='white', linewidth=0.5)

    ax.errorbar(x, means, yerr=[yerr_lo, yerr_hi],
                fmt='none', color='#111111', capsize=5, capthick=1.5,
                linewidth=1.5, zorder=4, label='5th–95th percentile')

    ax.axhline(baseline_mean_gp, color='#E24B4A', lw=1.8, ls='--',
               label=f'First Iteration mean GP (${baseline_mean_gp:,.0f} USD/yr)', zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(YEAR_LABELS)
    ax.set_ylabel('Mean Annual GP_General (USD/yr)')
    ax.set_title('S1 Optimal Policy — Mean Annual Gross Profit by Year\n'
                 'Pruning waste management — Bogotá, Colombia')
    ax.legend(fontsize=9, loc='upper left')
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f'${v:,.0f}'))
    ax.grid(axis='y', alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig('fig_A_gp_general_by_year.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print("Fig A saved → fig_A_gp_general_by_year.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG D — Optimized system vs. status quo — paired bars (USD/yr)
# ═══════════════════════════════════════════════════════════════════
def fig_D_mean_annual_gp(gp_general):
    """
    Paired bar chart: mean annual gross profit (USD/yr) over 5 years.
      Blue bars  — S1 optimal mean, whiskers 5–95th percentile
      Amber bars — status quo (Doña Juana), base scenario, no whiskers
    """
    means = np.mean(gp_general, axis=0)
    p5    = np.percentile(gp_general, 5,  axis=0)
    p95   = np.percentile(gp_general, 95, axis=0)
    yerr  = [means - p5, p95 - means]

    sq_base = np.array([v * TOTAL_TON for v in status_quo_trajectory('base')])
    sq_eff  = np.array([v * TOTAL_TON for v in status_quo_trajectory('efficiency')])
    sq_cp   = np.array([v * TOTAL_TON for v in status_quo_trajectory('cost_push')])
    yerr_sq = [sq_base - sq_cp, sq_eff - sq_base]

    x     = np.arange(len(YEARS))
    bar_w = 0.4

    fig, ax = plt.subplots(figsize=(8.5, 5))

    ax.bar(x - 0.2, means, width=bar_w, color='#185FA5',
           edgecolor='white', linewidth=0.5, zorder=3,
           label='Optimized system — mean GP')

    ax.errorbar(x - 0.2, means, yerr=yerr,
                fmt='none', color='#111111', capsize=5, capthick=1.5,
                linewidth=1.5, zorder=4)

    ax.bar(x + 0.2, sq_base, width=bar_w, color='#D98E04',
           edgecolor='white', linewidth=0.5, zorder=3,
           label='Status Quo — Estimated Mean GP for Actual Behaviour (USD/yr)')

    ax.errorbar(x + 0.2, sq_base, yerr=yerr_sq,
                fmt='none', color='#111111', capsize=5, capthick=1.5,
                linewidth=1.5, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(YEAR_LABELS)
    ax.set_ylabel('Mean Annual Gross Profit (USD/yr)')
    ax.set_title('Optimized System vs. Status Quo — Mean Annual Gross Profit by Year\n'
                 'Pruning waste management — Bogotá, Colombia')
    ax.legend(loc='upper left', fontsize=9)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f'${v:,.0f}'))
    ax.grid(axis='y', alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.text(0.5, -0.01,
             'Optimized-system bars: 5th–95th percentile across Monte Carlo runs.\n'
             'Status-quo whiskers: scenario range (cost-push lower, efficiency upper),'
             ' not a statistical confidence interval.',
             ha='center', va='top', fontsize=8, color='#777777', style='italic')

    fig.subplots_adjust(bottom=0.10)
    fig.tight_layout()
    fig.savefig('fig_D_mean_annual_gp.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print("Fig D saved → fig_D_mean_annual_gp.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG E — Status quo GP trajectory with scenario bands (USD/yr)
# ═══════════════════════════════════════════════════════════════════
def fig_E_status_quo_trajectory():
    """
    Bar chart of the status quo mean annual gross profit trajectory (USD/yr).
    Bars = base scenario; whiskers = cost-push (lower) to efficiency (upper).
    """
    base_t = status_quo_trajectory('base')
    push_t = status_quo_trajectory('cost_push')
    eff_t  = status_quo_trajectory('efficiency')

    base_y = np.array([v * TOTAL_TON for v in base_t])
    push_y = np.array([v * TOTAL_TON for v in push_t])
    eff_y  = np.array([v * TOTAL_TON for v in eff_t])
    yerr   = [base_y - push_y, eff_y - base_y]

    x = np.arange(len(YEARS))

    fig, ax = plt.subplots(figsize=(8.5, 5))

    ax.bar(x, base_y, width=0.5, color='#BA7517',
           edgecolor='white', linewidth=0.5, zorder=3)

    ax.errorbar(x, base_y, yerr=yerr,
                fmt='none', color='#111111', capsize=5, capthick=1.5,
                linewidth=1.5, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(YEAR_LABELS)
    ax.set_ylabel('Mean Annual Gross Profit (USD/yr)')
    ax.set_title('Status Quo Mean Annual Gross Profit Trajectory\n'
                 'Collection, Transport & Disposal at Doña Juana — Bogotá, Colombia')
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f'${v:,.0f}'))
    ax.grid(axis='y', alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.text(0.5, -0.02,
             'Bars: base scenario. Whiskers: efficiency (upper) to cost-push '
             '(lower) scenarios. Scaled by 67,283 t/yr estimated pruning waste.',
             ha='center', va='top', fontsize=8, color='#666666')

    fig.subplots_adjust(bottom=0.15)
    fig.tight_layout()
    fig.savefig('fig_E_status_quo.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print("Fig E saved → fig_E_status_quo.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG B — Mean GP by process per year, with error bars
# ═══════════════════════════════════════════════════════════════════
def fig_B_gp_by_process_by_year(gp_biochar, gp_composting, gp_biodig):
    """
    Grouped bar chart: 5 groups (years) × 3 bars (BC grey, CP green, BD teal).
    Error bars = 5th–95th percentile across 200 MC runs.
    """
    mean_bc  = np.mean(gp_biochar,    axis=0)
    mean_cp  = np.mean(gp_composting, axis=0)
    mean_bd  = np.mean(gp_biodig,     axis=0)
    p5_bc    = np.percentile(gp_biochar,    5,  axis=0)
    p95_bc   = np.percentile(gp_biochar,    95, axis=0)
    p5_cp    = np.percentile(gp_composting, 5,  axis=0)
    p95_cp   = np.percentile(gp_composting, 95, axis=0)
    p5_bd    = np.percentile(gp_biodig,     5,  axis=0)
    p95_bd   = np.percentile(gp_biodig,     95, axis=0)

    x      = np.arange(len(YEARS))
    bar_w  = 0.25
    offset = [-bar_w, 0, bar_w]

    process_data = [
        ('GP_Biochar',      mean_bc,  p5_bc,  p95_bc,  COL_BC),
        ('GP_Composting',   mean_cp,  p5_cp,  p95_cp,  COL_CP),
        ('GP_Biodigestion', mean_bd,  p5_bd,  p95_bd,  COL_BD),
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    for off, (label, mean_v, p5_v, p95_v, color) in zip(offset, process_data):
        ax.bar(x + off, mean_v, width=bar_w, label=label,
               color=color, edgecolor='white', linewidth=0.5, zorder=3)
        yerr_lo = mean_v - p5_v
        yerr_hi = p95_v - mean_v
        ax.errorbar(x + off, mean_v, yerr=[yerr_lo, yerr_hi],
                    fmt='none', color='#222222', capsize=4, capthick=1.0,
                    linewidth=1.0, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(YEAR_LABELS)
    ax.set_ylabel('Mean Annual GP by Process (USD/yr)')
    ax.set_title('S1 Optimal Policy — Gross Profit by Process and Year\n'
                 'Pruning waste management — Bogotá, Colombia')
    ax.legend(fontsize=9, loc='upper left')
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f'${v:,.0f}'))
    ax.grid(axis='y', alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig('fig_B_gp_by_process_by_year.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print("Fig B saved → fig_B_gp_by_process_by_year.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG C — Flow diagram helpers
# ═══════════════════════════════════════════════════════════════════
def _compute_t0_flows(results):
    """
    Compute material and financial flows at t=0 using optimal S1 policy
    rates and mean exogenous parameters.  Returns a flat dict of flows.
    """
    pp = results['S1']['params']

    # t=0 rates (frac=0 → use _0 values, then renormalise)
    a1 = pp['a1_0']; a2 = pp['a2_0']
    a3 = max(0.0, 1.0 - a1 - a2)
    s  = a1 + a2 + a3;  a1 /= s;  a2 /= s;  a3 /= s

    b1 = pp['b1_0']; b2 = pp['b2_0']
    b3 = max(0.0, 1.0 - b1 - b2)
    s  = b1 + b2 + b3;  b1 /= s;  b2 /= s;  b3 /= s

    tree_in  = NEW_TREE_MU    # 20 610 Ton/yr
    grass_in = NEW_GRASS_MU   # 43 673 Ton/yr

    # ── Allocation flows (Ton/yr) ──
    tree_bc  = tree_in  * a1;  tree_cp  = tree_in  * a2;  tree_bd  = tree_in  * a3
    grass_bc = grass_in * b1;  grass_cp = grass_in * b2;  grass_bd = grass_in * b3

    input_bc       = tree_bc  + grass_bc
    input_cp_direct= tree_cp  + grass_cp
    input_bd       = tree_bd  + grass_bd

    # ── Mean production rates ──
    pr_bc = 0.30;  pr_cp = 0.35;  pr_hu = 0.15
    pr_gas = 0.12; pr_dig = 0.62

    # ── Biochar plant (Ton/yr) ──
    prod_bc_total = input_bc * pr_bc
    prod_bc_sale  = prod_bc_total * 0.70
    bc_for_compost= prod_bc_total * 0.30
    bc_residue    = input_bc * (1.0 - pr_bc)

    # ── Biodigestion plant ──
    prod_gas_ton = input_bd * pr_gas
    prod_gas_m3  = prod_gas_ton * 1000.0 / GAS_DENSITY   # m3/yr
    digestate    = input_bd * pr_dig
    bd_residue   = max(0.0, input_bd - digestate - prod_gas_ton)

    # ── Composting plant (receives direct + bc_for_compost + digestate) ──
    input_cp    = input_cp_direct + bc_for_compost + digestate
    prod_compost= input_cp * pr_cp
    prod_humus  = input_cp * pr_hu
    cp_waste    = input_cp * (1.0 - pr_cp)   # same formula as model

    # ── Financial flows (mean prices / costs at t=0) ──
    bc_price = 131.0;  bc_cost_u  = 55.0
    cp_price =  70.0;  cp_cost_u  = 28.0
    hu_price =  93.0;  hu_cost_u  = 25.0
    gas_price=   0.70; gas_cost_u =  0.19

    gp_bc  = (bc_price - bc_cost_u)  * prod_bc_sale
    gp_cp  = ((cp_price - cp_cost_u) * prod_compost +
              (hu_price - hu_cost_u)  * prod_humus)
    gp_bd  = (gas_price - gas_cost_u) * prod_gas_m3
    gp_gen = gp_bc + gp_cp + gp_bd

    return dict(
        a1=a1, a2=a2, a3=a3, b1=b1, b2=b2, b3=b3,
        tree_in=tree_in,     grass_in=grass_in,
        tree_bc=tree_bc,     tree_cp=tree_cp,   tree_bd=tree_bd,
        grass_bc=grass_bc,   grass_cp=grass_cp, grass_bd=grass_bd,
        input_bc=input_bc,   input_cp_direct=input_cp_direct, input_bd=input_bd,
        prod_bc_total=prod_bc_total, prod_bc_sale=prod_bc_sale,
        bc_for_compost=bc_for_compost, bc_residue=bc_residue,
        prod_gas_ton=prod_gas_ton, prod_gas_m3=prod_gas_m3,
        digestate=digestate,   bd_residue=bd_residue,
        input_cp=input_cp,     prod_compost=prod_compost,
        prod_humus=prod_humus, cp_waste=cp_waste,
        gp_bc=gp_bc, gp_cp=gp_cp, gp_bd=gp_bd, gp_gen=gp_gen,
    )


# ═══════════════════════════════════════════════════════════════════
#  FIG C — Flow diagram
# ═══════════════════════════════════════════════════════════════════
def fig_C_flow_diagram(results):
    """
    Left-to-right flow diagram with 5 columns:
      Col 1: Waste sources   Col 2: Processes   Col 3: Products / Residuals
      Col 4: GP per process  Col 5: GP General
    Arrow width proportional to flow volume (1 lw ≈ 5 000 Ton/yr).
    Saved at 200 dpi.
    """
    f = _compute_t0_flows(results)

    FW, FH = 26, 11
    fig, ax = plt.subplots(figsize=(FW, FH))
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    ax.axis('off')
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    BW, BH = 3.0, 0.92   # box half-width pair and height

    # ── Column x centres ──
    xSrc = 2.0    # waste sources
    xPro = 8.0    # processes
    xOut = 14.5   # products / residuals
    xGPp = 20.0   # GP per process
    xGPt = 24.5   # GP general

    # ── Row y centres ──
    yBC = 8.5;  yCP = 5.5;  yBD = 2.5
    yTree = 8.0; yGrass = 3.0

    # ───────────────── drawing primitives ─────────────────
    def draw_box(cx, cy, lines, fc, ec='#333333',
                 dashed=False, fontsize=8.5, tc='white'):
        rect = FancyBboxPatch(
            (cx - BW/2, cy - BH/2), BW, BH,
            boxstyle='round,pad=0.08',
            facecolor=fc, edgecolor=ec,
            linewidth=1.1, linestyle='--' if dashed else '-')
        ax.add_patch(rect)
        ax.text(cx, cy, '\n'.join(lines),
                ha='center', va='center', fontsize=fontsize,
                color=tc, fontweight='bold', multialignment='center',
                linespacing=1.5)

    REF_TON = 5_000   # Ton/yr per lw unit
    REF_USD = 80_000  # USD/yr per lw unit

    def draw_arrow(x1, y1, x2, y2, ref_val, ref_scale,
                   color='#555555', rad=0.0, label='', ldy=0.20):
        lw = float(np.clip(ref_val / ref_scale, 1.2, 7.0))
        ap = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle='->', mutation_scale=13,
            color=color, linewidth=lw,
            connectionstyle=f'arc3,rad={rad}', zorder=4)
        ax.add_patch(ap)
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my + ldy, label, ha='center', va='bottom',
                    fontsize=7.2, color='#222', zorder=5)

    def T(v):   return f'{v:,.0f} T/yr'
    def M3(v):  return f'{v:,.0f} m³/yr'
    def USD(v):
        return (f'${v/1e6:.2f}M/yr' if abs(v) >= 1e6 else f'${v:,.0f}/yr')

    # ───────────────── Col 1: Waste sources ─────────────────
    draw_box(xSrc, yTree,  ['Tree Waste',  T(f['tree_in'])],  '#1B5E20')
    draw_box(xSrc, yGrass, ['Grass Waste', T(f['grass_in'])], '#33691E')

    # ───────────────── Col 2: Processes ─────────────────────
    draw_box(xPro, yBC, ['Biochar Plant',     T(f['input_bc'])], '#4A148C')
    draw_box(xPro, yCP, ['Composting Plant',  T(f['input_cp'])], '#01579B')
    draw_box(xPro, yBD, ['Biodig Plant',      T(f['input_bd'])], '#004D40')

    # ───────────────── Source → Process arrows ───────────────
    # Tree → (BC, CP, BD)
    draw_arrow(xSrc+BW/2, yTree, xPro-BW/2, yBC,
               f['tree_bc'],  REF_TON, '#2E7D32', rad=-0.05, label=T(f['tree_bc']))
    draw_arrow(xSrc+BW/2, yTree, xPro-BW/2, yCP,
               f['tree_cp'],  REF_TON, '#2E7D32', rad=0.12,  label=T(f['tree_cp']))
    draw_arrow(xSrc+BW/2, yTree, xPro-BW/2, yBD,
               f['tree_bd'],  REF_TON, '#2E7D32', rad=0.22,  label=T(f['tree_bd']))

    # Grass → (BC, CP, BD)
    draw_arrow(xSrc+BW/2, yGrass, xPro-BW/2, yBC,
               f['grass_bc'], REF_TON, '#558B2F', rad=-0.22, label=T(f['grass_bc']))
    draw_arrow(xSrc+BW/2, yGrass, xPro-BW/2, yCP,
               f['grass_cp'], REF_TON, '#558B2F', rad=-0.12, label=T(f['grass_cp']))
    draw_arrow(xSrc+BW/2, yGrass, xPro-BW/2, yBD,
               f['grass_bd'], REF_TON, '#558B2F', rad=0.05,  label=T(f['grass_bd']))

    # ───────────────── Inter-process flows ───────────────────
    # Biochar for compost (BC plant → CP plant, curved right)
    draw_arrow(xPro+0.35, yBC-BH/2, xPro+0.35, yCP+BH/2,
               f['bc_for_compost'], REF_TON, '#7B1FA2', rad=0.45,
               label=T(f['bc_for_compost']), ldy=0.12)

    # Digestate (BD plant → CP plant, curved left)
    draw_arrow(xPro-0.35, yBD+BH/2, xPro-0.35, yCP-BH/2,
               f['digestate'], REF_TON, '#00695C', rad=-0.45,
               label=T(f['digestate']), ldy=0.12)

    # ───────────────── Col 3: Products / Residuals ───────────
    # — Biochar outputs —
    y_bcs = yBC + 1.10   # biochar for sale
    y_bcr = yBC - 1.00   # biochar residue (grey dashed)
    draw_box(xOut, y_bcs, ['Biochar (sale)', T(f['prod_bc_sale'])], '#E65100')
    draw_box(xOut, y_bcr, ['Biochar Residue', T(f['bc_residue'])],
             '#9E9E9E', dashed=True, tc='#222')

    draw_arrow(xPro+BW/2, yBC, xOut-BW/2, y_bcs,
               f['prod_bc_sale'], REF_TON, '#E65100', label=T(f['prod_bc_sale']))
    draw_arrow(xPro+BW/2, yBC, xOut-BW/2, y_bcr,
               f['bc_residue'], REF_TON, '#9E9E9E', label=T(f['bc_residue']))

    # — Composting outputs —
    y_cpc = yCP + 1.20   # compost
    y_hum = yCP + 0.05   # humus
    y_cpw = yCP - 1.10   # compost waste (grey dashed)
    draw_box(xOut, y_cpc, ['Compost', T(f['prod_compost'])], '#1565C0')
    draw_box(xOut, y_hum, ['Humus',   T(f['prod_humus'])],   '#1976D2')
    draw_box(xOut, y_cpw, ['Compost Waste', T(f['cp_waste'])],
             '#9E9E9E', dashed=True, tc='#222')

    draw_arrow(xPro+BW/2, yCP, xOut-BW/2, y_cpc,
               f['prod_compost'], REF_TON, '#1565C0', label=T(f['prod_compost']))
    draw_arrow(xPro+BW/2, yCP, xOut-BW/2, y_hum,
               f['prod_humus'],  REF_TON, '#1976D2', label=T(f['prod_humus']))
    draw_arrow(xPro+BW/2, yCP, xOut-BW/2, y_cpw,
               f['cp_waste'],   REF_TON, '#BDBDBD', label=T(f['cp_waste']))

    # — Biodigestion outputs —
    y_gas = yBD + 1.00   # biogas
    y_bdr = yBD - 1.00   # BD residue (grey dashed)
    draw_box(xOut, y_gas, ['Biogas', M3(f['prod_gas_m3'])], '#00838F')
    draw_box(xOut, y_bdr, ['BD Residue', T(f['bd_residue'])],
             '#9E9E9E', dashed=True, tc='#222')

    # gas arrow: scale by m3 reference (much larger numbers)
    draw_arrow(xPro+BW/2, yBD, xOut-BW/2, y_gas,
               f['prod_gas_m3'], 50_000, '#00838F', label=M3(f['prod_gas_m3']))
    draw_arrow(xPro+BW/2, yBD, xOut-BW/2, y_bdr,
               f['bd_residue'],  REF_TON, '#9E9E9E', label=T(f['bd_residue']))

    # ───────────────── Col 4: GP per process ─────────────────
    draw_box(xGPp, yBC, ['GP Biochar',      USD(f['gp_bc'])], '#E65100')
    draw_box(xGPp, yCP, ['GP Composting',   USD(f['gp_cp'])], '#1565C0')
    draw_box(xGPp, yBD, ['GP Biodigestion', USD(f['gp_bd'])], '#004D40')

    draw_arrow(xOut+BW/2, y_bcs, xGPp-BW/2, yBC,
               abs(f['gp_bc']), REF_USD, '#E65100')
    draw_arrow(xOut+BW/2, y_cpc, xGPp-BW/2, yCP,
               abs(f['gp_cp'])/2, REF_USD, '#1565C0', rad=-0.08)
    draw_arrow(xOut+BW/2, y_hum, xGPp-BW/2, yCP,
               abs(f['gp_cp'])/2, REF_USD, '#1976D2', rad=0.08)
    draw_arrow(xOut+BW/2, y_gas, xGPp-BW/2, yBD,
               abs(f['gp_bd']), REF_USD, '#00838F')

    # ───────────────── Col 5: GP General ─────────────────────
    draw_box(xGPt, yCP,
             ['GP General', USD(f['gp_gen'])],
             '#B71C1C', fontsize=9.5)

    draw_arrow(xGPp+BW/2, yBC, xGPt-BW/2, yCP,
               abs(f['gp_bc']), REF_USD, '#E65100', rad=-0.18)
    draw_arrow(xGPp+BW/2, yCP, xGPt-BW/2, yCP,
               abs(f['gp_cp']), REF_USD, '#1565C0', rad=0.0)
    draw_arrow(xGPp+BW/2, yBD, xGPt-BW/2, yCP,
               abs(f['gp_bd']), REF_USD, '#004D40', rad=0.18)

    # ───────────────── Column headers ────────────────────────
    hdr_y = FH - 0.35
    for xc, lbl in [
        (xSrc, 'Waste\nSources'),
        (xPro, 'Valorisation\nProcesses'),
        (xOut, 'Products &\nResiduals'),
        (xGPp, 'Process\nGross Profit'),
        (xGPt, 'Total\nGross Profit'),
    ]:
        ax.text(xc, hdr_y, lbl, ha='center', va='top',
                fontsize=9, color='#555555', fontstyle='italic',
                multialignment='center')

    # ───────────────── Legend for residuals ──────────────────
    legend_patch = mpatches.Patch(
        facecolor='#9E9E9E', edgecolor='#333', linestyle='--',
        linewidth=1, label='Residual / waste flows (dashed border)')
    ax.legend(handles=[legend_patch], loc='lower right',
              fontsize=8, framealpha=0.9)

    # ───────────────── Title ─────────────────────────────────
    ax.set_title(
        'Material & Financial Flow Diagram — S1 Optimal Policy  '
        '(t = 0, mean parameters)\n'
        'Pruning Waste Management System — Bogotá, Colombia',
        fontsize=11, fontweight='bold', pad=6, color='#1A1A1A')

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig('fig_C_flow_diagram.png', dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print("Fig C saved → fig_C_flow_diagram.png")


# ═══════════════════════════════════════════════════════════════════
#  FIG F — Three-level comparison: optimal / first iteration / status quo
# ═══════════════════════════════════════════════════════════════════
def fig_F_three_level_gp(gp_general, gp_fi_general):
    """
    Paired bars (optimal at x-0.2, first iteration at x+0.2) with the
    status quo base trajectory overlaid as a line with diamond markers.
    Whiskers show 5–95th percentile for both bar series.
    """
    opt_means = np.mean(gp_general,    axis=0)
    opt_p5    = np.percentile(gp_general,    5,  axis=0)
    opt_p95   = np.percentile(gp_general,    95, axis=0)
    opt_yerr  = [opt_means - opt_p5, opt_p95 - opt_means]

    fi_means  = np.mean(gp_fi_general, axis=0)
    fi_p5     = np.percentile(gp_fi_general, 5,  axis=0)
    fi_p95    = np.percentile(gp_fi_general, 95, axis=0)
    fi_yerr   = [fi_means - fi_p5, fi_p95 - fi_means]

    sq_per_year = np.array([v * TOTAL_TON for v in status_quo_trajectory('base')])

    x     = np.arange(len(YEARS))
    bar_w = 0.4

    fig, ax = plt.subplots(figsize=(8.5, 5))

    ax.bar(x - 0.2, opt_means, width=bar_w, color='#185FA5',
           edgecolor='white', linewidth=0.5, zorder=3,
           label='Optimized system')
    ax.errorbar(x - 0.2, opt_means, yerr=opt_yerr,
                fmt='none', color='#111111', capsize=5, capthick=1.5,
                linewidth=1.5, zorder=4)

    ax.bar(x + 0.2, fi_means, width=bar_w, color='#8FA9C2',
           edgecolor='white', linewidth=0.5, zorder=3,
           label='First Iteration (initial configuration)')
    ax.errorbar(x + 0.2, fi_means, yerr=fi_yerr,
                fmt='none', color='#444444', capsize=4, capthick=1.0,
                linewidth=1.0, zorder=4)

    ax.plot(x, sq_per_year, color='#D98E04', lw=2.0, marker='D',
            markersize=5, zorder=6,
            label='Status Quo — Estimated Mean GP for Actual Behaviour (USD/yr)')

    ax.set_xticks(x)
    ax.set_xticklabels(YEAR_LABELS)
    ax.set_ylabel('Mean Annual Gross Profit (USD/yr)')
    ax.set_title('Three-Level Comparison — Optimized vs. First Iteration vs. Status Quo\n'
                 'Mean Annual Gross Profit — Bogotá, Colombia')
    ax.legend(loc='upper left', fontsize=9)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f'${v:,.0f}'))
    ax.grid(axis='y', alpha=0.25, lw=0.5, zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig('fig_F_three_level_gp.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    print("Fig F saved → fig_F_three_level_gp.png")


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    results, gp_rows = load_data()

    # Baseline mean GP (scalar, USD/yr) — for the dashed reference line in Fig A
    baseline_mean_gp = results['baseline']['stats']['mean']

    # Determine number of MC runs from CSV
    run_ids = {r['run_id'] for r in gp_rows}
    n_runs  = max(run_ids) + 1

    gp_general, gp_biochar, gp_composting, gp_biodig = aggregate_by_year(
        gp_rows, n_runs=n_runs)

    # Load and aggregate First Iteration GP data
    fi_rows = []
    with open('gp_by_period_first_iteration.csv', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            fi_rows.append({
                'run_id':          int(row['run_id']),
                'year':            int(row['year']),
                'GP_Biochar':      float(row['GP_Biochar']),
                'GP_Composting':   float(row['GP_Composting']),
                'GP_Biodigestion': float(row['GP_Biodigestion']),
                'GP_General':      float(row['GP_General']),
            })
    fi_n_runs = max(r['run_id'] for r in fi_rows) + 1
    gp_fi_general, *_ = aggregate_by_year(fi_rows, n_runs=fi_n_runs)

    fig_A_gp_general_by_year(gp_general, baseline_mean_gp)
    fig_D_mean_annual_gp(gp_general)
    fig_E_status_quo_trajectory()
    fig_F_three_level_gp(gp_general, gp_fi_general)
    fig_B_gp_by_process_by_year(gp_biochar, gp_composting, gp_biodig)
    fig_C_flow_diagram(results)

    print("\nAll figures saved.")
