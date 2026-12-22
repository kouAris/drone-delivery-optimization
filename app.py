"""
Drone Delivery Optimization — Interactive Solver
Single-page app: configure any instance and run any combination of solvers.
"""

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import pulp

_ROOT = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from instance_generator import generate_instance, arc_crosses_no_fly_zone
from utils import get_dist_matrix, total_cost, route_cost
from visualization import plot_instance, plot_solution, plot_convergence
from exact_solver import branch_and_bound
from genetic_algorithm import genetic_algorithm
from simulated_annealing import simulated_annealing

# ── Page ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Drone Delivery Solver",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.title("Drone Delivery Optimization — Custom Solver")

def _fig(ax):
    fig = ax.get_figure()
    plt.close(fig)
    return fig

# ── Inline MILP solver ───────────────────────────────────────────────────────
def _solve_milp(instance, time_limit=120):
    n, m  = instance["n_customers"], instance["n_drones"]
    D     = get_dist_matrix(instance)
    q     = instance["demands"]
    B     = instance["battery_capacity"]
    W     = instance["payload_capacity"]
    locs  = instance["locations"]
    zones = instance.get("no_fly_zones", [])
    N  = list(range(n + 1))
    Np = list(range(1, n + 1))
    K  = list(range(m))
    forbidden = {
        (i, j) for i in N for j in N if i != j
        if arc_crosses_no_fly_zone(locs[i], locs[j], zones)
    }
    mdl = pulp.LpProblem("DDOP", pulp.LpMinimize)
    x   = pulp.LpVariable.dicts(
        "x", [(i, j, k) for i in N for j in N for k in K if i != j], cat="Binary")
    u   = pulp.LpVariable.dicts(
        "u", [(i, k) for i in Np for k in K], lowBound=1, upBound=n, cat="Continuous")
    mdl += pulp.lpSum(D[i,j]*x[i,j,k] for i in N for j in N for k in K if i!=j)
    for j in Np:
        mdl += pulp.lpSum(x[i,j,k] for i in N for k in K if i!=j) == 1
    for j in N:
        for k in K:
            mdl += (pulp.lpSum(x[i,j,k] for i in N if i!=j) ==
                    pulp.lpSum(x[j,i,k] for i in N if i!=j))
    for k in K:
        mdl += pulp.lpSum(x[0,j,k] for j in Np) <= 1
        mdl += pulp.lpSum(q[j]*pulp.lpSum(x[i,j,k] for i in N if i!=j) for j in Np) <= W
        mdl += pulp.lpSum(D[i,j]*x[i,j,k] for i in N for j in N if i!=j) <= B
    for (i,j) in forbidden:
        for k in K:
            mdl += x[i,j,k] == 0
    for i in Np:
        for j in Np:
            if i != j:
                for k in K:
                    mdl += u[i,k] - u[j,k] + n*x[i,j,k] <= n-1
    solver = pulp.PULP_CBC_CMD(timeLimit=time_limit, msg=0)
    t0 = time.time()
    mdl.solve(solver)
    rt = time.time() - t0
    status = pulp.LpStatus[mdl.status]
    obj    = pulp.value(mdl.objective)
    if obj is None:
        return dict(status=status, routes=None, total_cost=None, runtime=round(rt,3))
    routes = []
    for k in K:
        route, cur, seen = [], 0, {0}
        for _ in range(n):
            nxt = next((j for j in Np if j not in seen
                        and pulp.value(x[cur,j,k]) is not None
                        and pulp.value(x[cur,j,k]) > 0.5), None)
            if nxt is None: break
            route.append(nxt); seen.add(nxt); cur = nxt
        routes.append(route)
    return dict(status=status, routes=routes, total_cost=round(obj,4), runtime=round(rt,3))

# ═════════════════════════════════════════════════════════════════════════════
# INSTANCE CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════
st.header("Instance")

col1, col2, col3 = st.columns(3)
with col1:
    n_custom = st.number_input("Customers (n)", min_value=2, value=10, step=1)
with col2:
    m_custom = st.number_input("Drones (m)", min_value=1, value=3, step=1)
with col3:
    seed_custom = st.number_input("Seed", min_value=0, value=42, step=1)

col4, col5 = st.columns(2)
with col4:
    battery_custom = st.number_input(
        "Battery capacity (max route distance per drone)",
        min_value=10, value=300, step=10,
        help="Each drone's total route distance cannot exceed this value.")
with col5:
    payload_custom = st.number_input(
        "Payload capacity (max weight per drone)",
        min_value=1, value=50, step=1,
        help="Each drone's total delivery weight cannot exceed this value.")

# Preview instance on the map
if st.button("Preview instance"):
    inst_prev = generate_instance(int(n_custom), int(m_custom), int(seed_custom))
    inst_prev["battery_capacity"] = float(battery_custom)
    inst_prev["payload_capacity"] = float(payload_custom)
    col_map, col_info = st.columns([3, 2])
    with col_map:
        ax = plot_instance(inst_prev, show=False)
        st.pyplot(_fig(ax))
    with col_info:
        st.table(pd.DataFrame({
            "Parameter": ["Customers (n)", "Drones (m)", "Battery", "Payload",
                          "No-fly zones", "Total demand", "Fleet capacity"],
            "Value": [
                inst_prev["n_customers"], inst_prev["n_drones"],
                f"{inst_prev['battery_capacity']:.0f}",
                f"{inst_prev['payload_capacity']:.1f}",
                len(inst_prev.get("no_fly_zones", [])),
                f"{sum(inst_prev['demands'][1:]):.1f}",
                f"{inst_prev['n_drones'] * inst_prev['payload_capacity']:.1f}",
            ],
        }).set_index("Parameter"))
        total_d = sum(inst_prev['demands'][1:])
        fleet_c = inst_prev['n_drones'] * inst_prev['payload_capacity']
        if total_d > fleet_c:
            st.error(
                f"Total demand ({total_d:.1f}) exceeds fleet capacity ({fleet_c:.1f}). "
                "Increase payload or add drones — not all customers can be served."
            )

st.divider()

# ═════════════════════════════════════════════════════════════════════════════
# SOLVER CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════
st.header("Solvers")

with st.expander("Exact methods", expanded=True):
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        run_milp = st.checkbox("MILP (exact, PuLP/CBC)")
        tl_milp  = st.number_input("MILP time limit (s)", min_value=5, value=60, step=5,
                                    disabled=not run_milp)
        if run_milp and n_custom > 15:
            st.warning(f"MILP is typically infeasible beyond n=15 within any practical time limit.")
    with col_e2:
        run_bnb  = st.checkbox("Branch & Bound (exact)")
        tl_bnb   = st.number_input("B&B time limit (s)", min_value=5, value=60, step=5,
                                    disabled=not run_bnb)
        if run_bnb and n_custom > 12:
            st.warning(f"B&B becomes intractable beyond n≈12.")

with st.expander("Genetic Algorithm", expanded=True):
    run_ga = st.checkbox("Genetic Algorithm", value=True)
    if run_ga:
        cg1, cg2, cg3, cg4 = st.columns(4)
        with cg1: ga_pop  = st.number_input("Population size", 10, 500, 50, step=10)
        with cg2: ga_gens = st.number_input("Generations",     10, 2000, 200, step=10)
        with cg3: ga_cx   = st.slider("Crossover rate", 0.0, 1.0, 0.8, 0.05)
        with cg4: ga_mut  = st.slider("Mutation rate",  0.0, 1.0, 0.2, 0.05)

with st.expander("Simulated Annealing", expanded=True):
    run_sa = st.checkbox("Simulated Annealing", value=True)
    if run_sa:
        cs1, cs2, cs3, cs4 = st.columns(4)
        with cs1: sa_T0    = st.number_input("T₀ (initial temp)", 10, 10000, 1000, step=100)
        with cs2: sa_alpha = st.slider("Cooling rate α", 0.900, 0.999, 0.995, 0.001,
                                       format="%.3f")
        with cs3: sa_iters = st.number_input("Iterations", 1000, 500000, 10000, step=1000)
        with cs4: sa_Tmin  = st.number_input("T_min (stop)", 0.001, 10.0, 0.1, step=0.01,
                                              format="%.3f")

st.divider()

# ═════════════════════════════════════════════════════════════════════════════
# RUN
# ═════════════════════════════════════════════════════════════════════════════
if not any([run_milp, run_bnb,
            run_ga if 'run_ga' in dir() else False,
            run_sa if 'run_sa' in dir() else False]):
    st.info("Select at least one solver above, then click Run.")

run_btn = st.button("Run solvers", type="primary", use_container_width=True)

if run_btn:
    inst_c = generate_instance(int(n_custom), int(m_custom), int(seed_custom))
    inst_c["battery_capacity"] = float(battery_custom)
    inst_c["payload_capacity"] = float(payload_custom)
    inst_c["name"] = f"n{n_custom}_m{m_custom}_s{seed_custom}"
    D_c = get_dist_matrix(inst_c)

    # Feasibility pre-check
    total_d = sum(inst_c['demands'][1:])
    fleet_c = inst_c['n_drones'] * inst_c['payload_capacity']
    if total_d > fleet_c:
        st.error(
            f"Total demand ({total_d:.1f}) > fleet capacity ({fleet_c:.1f}). "
            "Some customers will be unserviceable. Increase payload or drones."
        )

    # Instance map
    with st.expander("Instance map", expanded=True):
        ax_map = plot_instance(inst_c, show=False)
        st.pyplot(_fig(ax_map))

    results_c   = {}
    histories_c = {}

    n_solvers = sum([run_milp, run_bnb, run_ga, run_sa])
    progress  = st.progress(0, text="Starting…")
    done      = 0

    if run_milp:
        progress.progress(done / n_solvers, text="Running MILP…")
        with st.spinner("MILP — building and solving model…"):
            results_c["MILP"] = _solve_milp(inst_c, time_limit=int(tl_milp))
        done += 1
        progress.progress(done / n_solvers, text="MILP done.")

    if run_bnb:
        progress.progress(done / n_solvers, text="Running B&B…")
        with st.spinner("Branch & Bound — exploring tree…"):
            res = branch_and_bound(inst_c, time_limit=int(tl_bnb), dist_matrix=D_c)
        results_c["BnB"] = dict(
            status=res.status, routes=res.routes, total_cost=res.total_cost,
            runtime=res.runtime, nodes_explored=res.nodes_explored,
            nodes_pruned=res.nodes_pruned_lb + res.nodes_pruned_feas,
        )
        done += 1
        progress.progress(done / n_solvers, text="B&B done.")

    if run_ga:
        progress.progress(done / n_solvers, text="Running Genetic Algorithm…")
        with st.spinner("Genetic Algorithm…"):
            res = genetic_algorithm(
                inst_c, dist_matrix=D_c,
                population_size=int(ga_pop), generations=int(ga_gens),
                crossover_rate=float(ga_cx), mutation_rate=float(ga_mut),
                elite_fraction=0.1, tournament_size=3,
            )
        results_c["GA"]   = res
        histories_c["GA"] = res["history"]
        done += 1
        progress.progress(done / n_solvers, text="GA done.")

    if run_sa:
        progress.progress(done / n_solvers, text="Running Simulated Annealing…")
        with st.spinner("Simulated Annealing…"):
            res = simulated_annealing(
                inst_c, dist_matrix=D_c,
                T0=float(sa_T0), alpha=float(sa_alpha),
                max_iterations=int(sa_iters), min_temp=float(sa_Tmin),
            )
        results_c["SA"]   = res
        histories_c["SA"] = res["history"]
        done += 1

    progress.progress(1.0, text="All solvers done.")
    progress.empty()

    # ── Results summary table ─────────────────────────────────────────────
    st.subheader("Results")
    rows = []
    for method, res in results_c.items():
        n_vis = sum(len(r) for r in res["routes"]) if res.get("routes") else 0
        row = {
            "Method":       method,
            "Status":       res.get("status", "—"),
            "Cost":         f"{res['total_cost']:.4f}" if res.get("total_cost") is not None else "—",
            "Customers":    f"{n_vis} / {int(n_custom)}",
            "Runtime (s)":  f"{res['runtime']:.3f}" if res.get("runtime") is not None else "—",
        }
        if method == "BnB":
            row["Nodes explored"] = res.get("nodes_explored", "—")
            row["Nodes pruned"]   = res.get("nodes_pruned", "—")
        if method == "GA":
            row["Generations"] = res.get("generations_run", "—")
        if method == "SA":
            row["Iterations"]  = res.get("iterations_run", "—")
        if n_vis < int(n_custom):
            row["Status"] = row["Status"] + " ⚠ incomplete"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows).set_index("Method"), use_container_width=True)

    # ── Route maps ────────────────────────────────────────────────────────
    valid = [(m, r) for m, r in results_c.items() if r.get("routes")]
    if valid:
        st.subheader("Routes")
        cols = st.columns(min(len(valid), 3))
        for col, (method, res) in zip(cols, valid):
            with col:
                cost_str = f"{res['total_cost']:.2f}" if res["total_cost"] else "n/a"
                ax = plot_solution(
                    inst_c, res["routes"],
                    title=f"{method}  cost={cost_str}",
                    show=False,
                )
                st.pyplot(_fig(ax))

    # ── Convergence curves ────────────────────────────────────────────────
    if histories_c:
        st.subheader("Convergence")
        from visualization import plot_convergence
        ax_conv = plot_convergence(
            list(histories_c.values()),
            labels=list(histories_c.keys()),
            title="Best Cost vs. Iteration / Generation",
            show=False,
        )
        st.pyplot(_fig(ax_conv))

    st.session_state["last_run"] = {"instance": inst_c, "results": results_c}
