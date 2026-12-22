import math
import time

import numpy as np

from utils import get_dist_matrix, route_cost
from instance_generator import arc_crosses_no_fly_zone
from operators import repair, relocate, swap, two_opt, solution_cost


# Internal helpers  (mirror the fast helpers in genetic_algorithm.py)

def _unpack(instance):
    return (
        instance['demands'],
        instance['battery_capacity'],
        instance['payload_capacity'],
        instance['locations'],
        instance.get('no_fly_zones', []),
    )


def _route_ok(route, D, demands, B, W, locs, zones):
    """Fast combined feasibility check (payload + battery + no-fly)."""
    if sum(demands[c] for c in route) > W:
        return False
    if route_cost(route, D) > B:
        return False
    if zones:
        path = [0] + list(route) + [0]
        for a, b in zip(path, path[1:]):
            if arc_crosses_no_fly_zone(locs[a], locs[b], zones):
                return False
    return True


# Greedy nearest-neighbour construction

def greedy_nn(instance, D):
    """
    Build a greedy nearest-neighbour initial solution.

    Construction phase
    ------------------
    Maintain the current tail node and accumulated stats for each drone.
    At each step, among all feasible (drone k, unvisited customer c) pairs,
    pick the one with the shortest arc D[tail_k → c] and add c to route k.
    Repeat until no feasible pair remains.

    Repair phase
    ------------
    Any customer not placed during construction is reinserted via the
    cheapest feasible position across all routes (operators.repair).

    Parameters
    ----------
    instance : problem instance dict
    D        : (n+1) × (n+1) numpy distance matrix

    Returns
    -------
    list of m route-lists (all feasible after repair).
    """
    demands, B, W, locs, zones = _unpack(instance)
    m      = instance['n_drones']

    routes  = [[] for _ in range(m)]
    weights = [0.0] * m
    dists   = [0.0] * m
    ends    = [0]   * m
    unvis   = set(range(1, instance['n_customers'] + 1))

    changed = True
    while changed and unvis:
        changed   = False
        best_pair = None
        best_arc  = math.inf

        for k in range(m):
            for c in unvis:
                arc   = float(D[ends[k]][c])
                ret   = float(D[c][0])
                trial = routes[k] + [c]
                if (weights[k] + demands[c] <= W
                        and dists[k] + arc + ret <= B
                        and _route_ok(trial, D, demands, B, W, locs, zones)
                        and arc < best_arc):
                    best_arc  = arc
                    best_pair = (k, c)

        if best_pair is not None:
            k, c = best_pair
            routes[k].append(c)
            weights[k] += demands[c]
            dists[k]   += float(D[ends[k]][c])
            ends[k]     = c
            unvis.discard(c)
            changed = True

    if unvis:
        # Build a partial solution with only the constructed routes,
        # append unvisited as a stub so repair() can attempt reinsertion.
        for c in unvis:
            routes[0].append(c)   # force into first route; repair fixes it
        routes = repair(routes, instance, D)

    return routes


# Main solver

def simulated_annealing(
    instance,
    dist_matrix    = None,
    T0:      float = 1000.0,
    alpha:   float = 0.995,
    max_iterations: int   = 10_000,
    min_temp:       float = 0.1,
    log_interval:   int   = 50,
    time_limit:     float = 300.0,
    seed                  = None,
):
    """
    Simulated Annealing for the Drone-Based Delivery Optimization Problem.

    Parameters
    ----------
    instance       : problem instance dict
    dist_matrix    : optional pre-computed (n+1)×(n+1) distance matrix
    T0             : initial temperature                     (default 1000)
    alpha          : geometric cooling rate  T←T×alpha       (default 0.995)
    max_iterations : hard iteration limit                    (default 10 000)
    min_temp       : stop when T drops below this threshold  (default 0.1)
    log_interval   : record best cost every N iterations     (default 50)
    time_limit     : wall-clock budget in seconds            (default 300)
    seed           : integer seed for reproducibility

    Returns
    -------
    dict with keys:
        routes         : list[list[int]]  — best solution found
        total_cost     : float            — best objective value
        runtime        : float            — wall-clock seconds
        history        : list[float]      — best cost sampled every
                          log_interval iterations
        iterations_run : int
    """
    t0  = time.perf_counter()
    rng = np.random.default_rng(seed)
    D   = (get_dist_matrix(instance)
           if dist_matrix is None
           else np.asarray(dist_matrix, dtype=float))

    m = instance['n_drones']
    n = instance['n_customers']

    # ── Initialise: try greedy NN plus several random permutations,
    #    keep the candidate that covers the most customers (breaks ties
    #    by lowest cost). This ensures SA always starts from a complete
    #    solution when one is constructible, regardless of greedy order.
    from genetic_algorithm import _random_individual
    candidates = [greedy_nn(instance, D)]
    for _ in range(9):
        candidates.append(_random_individual(instance, D, rng))

    def _coverage(routes):
        return sum(len(r) for r in routes)

    curr_routes = max(candidates,
                      key=lambda r: (_coverage(r), -solution_cost(r, D)))
    curr_cost   = solution_cost(curr_routes, D)
    best_routes = [r[:] for r in curr_routes]
    best_cost   = curr_cost

    T       = T0
    history = [best_cost]   # index 0 = initial solution
    it      = 0

    for it in range(max_iterations):
        if T < min_temp:
            break
        if (time.perf_counter() - t0) >= time_limit:
            break

        op        = int(rng.integers(0, 3))   # 0=relocate  1=swap  2=two_opt
        candidate = None

        non_empty = [k for k in range(m) if curr_routes[k]]
        if not non_empty:
            T *= alpha
            continue

        if op == 0:
            src_k   = int(rng.choice(non_empty))
            src_idx = int(rng.integers(0, len(curr_routes[src_k])))
            others  = [k for k in range(m) if k != src_k]
            if others:
                dst_k   = int(rng.choice(others))
                ins_pos = int(rng.integers(0, len(curr_routes[dst_k]) + 1))
                candidate = relocate(curr_routes, src_k, src_idx,
                                     dst_k, ins_pos, instance, D)

        elif op == 1:
            if len(non_empty) >= 2:
                k1, k2 = [int(x) for x in rng.choice(non_empty, 2, replace=False)]
                idx1   = int(rng.integers(0, len(curr_routes[k1])))
                idx2   = int(rng.integers(0, len(curr_routes[k2])))
            else:
                k1 = k2 = int(non_empty[0])
                if len(curr_routes[k1]) < 2:
                    T *= alpha
                    continue
                idx1, idx2 = [int(x) for x in
                               rng.choice(len(curr_routes[k1]), 2, replace=False)]
            candidate = swap(curr_routes, k1, idx1, k2, idx2, instance, D)

        else:
            long_k = [k for k in range(m) if len(curr_routes[k]) >= 2]
            if long_k:
                k = int(rng.choice(long_k))
                L = len(curr_routes[k])
                i = int(rng.integers(0, L - 1))
                j = int(rng.integers(i + 1, L))
                candidate = two_opt(curr_routes, k, i, j, instance, D)

        if candidate is not None:
            cand_cost = solution_cost(candidate, D)
            delta     = cand_cost - curr_cost

            if delta < 0 or rng.random() < math.exp(-delta / T):
                curr_routes = candidate
                curr_cost   = cand_cost
                if curr_cost < best_cost:
                    best_cost   = curr_cost
                    best_routes = [r[:] for r in curr_routes]

        T *= alpha

        if (it + 1) % log_interval == 0:
            history.append(best_cost)

    elapsed = time.perf_counter() - t0
    return {
        'routes'        : best_routes,
        'total_cost'    : round(best_cost, 6),
        'runtime'       : round(elapsed, 4),
        'history'       : history,
        'iterations_run': it + 1,
    }
