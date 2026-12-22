import math
import time

import numpy as np

from utils import get_dist_matrix, route_cost
from instance_generator import arc_crosses_no_fly_zone
from operators import repair, relocate, swap, two_opt, solution_cost


# Internal helpers

def _unpack(instance):
    return (
        instance['demands'],
        instance['battery_capacity'],
        instance['payload_capacity'],
        instance['locations'],
        instance.get('no_fly_zones', []),
    )


def _route_ok(route, D, demands, B, W, locs, zones):
    """Inline feasibility check (payload + battery + no-fly zones)."""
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


# Giant-tour decoder

def _greedy_split(perm, instance, D):
    """
    Decode a flat customer permutation into m drone routes.

    Customers are processed left to right.  Each customer is appended to
    the current drone route when doing so keeps the route feasible (payload,
    battery, no-fly).  When the current drone cannot accommodate it, the
    next idle drone is used.  Overflow onto the last drone is accepted
    and left for repair() to resolve.

    Parameters
    ----------
    perm     : sequence of n customer indices (1-based integers)
    instance : problem instance dict
    D        : (n+1) × (n+1) numpy distance matrix

    Returns
    -------
    list of m route-lists — may contain infeasible routes; caller repairs.
    """
    demands, B, W, locs, zones = _unpack(instance)
    m      = instance['n_drones']
    routes = [[] for _ in range(m)]
    k      = 0

    for c in perm:
        c = int(c)
        trial = routes[k] + [c]
        if _route_ok(trial, D, demands, B, W, locs, zones):
            routes[k].append(c)
        elif k < m - 1:
            k += 1
            routes[k].append(c)
        else:
            routes[k].append(c)   # overflow: repair fixes it

    return routes


# OX crossover

def _ox_crossover(p1, p2, rng):
    """
    Order Crossover (OX) on two parent permutations of length n.

    Steps
    -----
    1. Choose two random cut points a ≤ b (uniform, without replacement).
    2. Copy p1[a : b+1] into the child at the same positions.
    3. Fill remaining positions left-to-right (wrapping at the end) with
       elements from p2 in their p2 order, skipping those already placed.

    Returns a new list of the same length as p1.
    """
    n    = len(p1)
    a, b = sorted(rng.choice(n, 2, replace=False).tolist())

    child  = [None] * n
    child[a : b + 1] = p1[a : b + 1]
    placed = set(child[a : b + 1])

    fill = [x for x in (p2[b + 1:] + p2[: b + 1]) if x not in placed]
    pos  = (b + 1) % n
    for x in fill:
        while child[pos] is not None:   # skip positions already copied from p1
            pos = (pos + 1) % n
        child[pos] = x
        pos = (pos + 1) % n

    return child


# Individual construction

def _flatten(routes, n_customers=None):
    """
    Flatten m route-lists into a giant-tour permutation.

    If *n_customers* is given, any customer in 1..n not already in a route
    is appended at the end.  This guarantees a complete permutation even
    when repair() could not place every customer (genuinely infeasible
    singleton routes), preventing OX crossover from receiving short inputs.
    """
    perm = [c for route in routes for c in route]
    if n_customers is not None:
        visited = set(perm)
        perm += [c for c in range(1, n_customers + 1) if c not in visited]
    return perm


def _make_individual(perm, instance, D):
    """Decode a permutation and repair the resulting routes."""
    routes = _greedy_split(perm, instance, D)
    return repair(routes, instance, D)


def _random_individual(instance, D, rng):
    """Generate one random feasible individual."""
    n    = instance['n_customers']
    perm = rng.permutation(np.arange(1, n + 1)).tolist()
    return _make_individual(perm, instance, D)


# Penalised fitness

# Penalty added per unvisited customer.  Large enough that any complete
# solution beats any incomplete one (grid is 100×100, so worst total
# distance ≪ 1 000 000).
_MISS_PENALTY = 1_000_000.0


def _fitness(routes, D, n_customers):
    """
    Total route distance + a large penalty for every unvisited customer.

    Using this instead of bare solution_cost() prevents the GA from
    treating customer-dropping as a cost reduction.
    """
    n_visited = sum(len(r) for r in routes)
    missing   = n_customers - n_visited
    return solution_cost(routes, D) + missing * _MISS_PENALTY


# Selection

def _tournament_select(population, fitnesses, size, rng):
    """
    Tournament selection: draw *size* candidates and return the one
    with the lowest fitness (= total cost).
    """
    candidates = rng.choice(len(population), size, replace=False).tolist()
    winner     = min(candidates, key=lambda i: fitnesses[i])
    return population[winner]


# Mutation

def _mutate(routes, instance, D, rng, mutation_rate):
    """
    Apply a random neighbourhood move with probability *mutation_rate*.

    Operator chosen uniformly at random:
      0 — relocate : move a customer to another route
      1 — swap     : exchange two customers between routes
      2 — two_opt  : reverse a segment within one route

    Returns the mutated routes, or the original if the move is infeasible.
    """
    if rng.random() > mutation_rate:
        return routes

    m         = instance['n_drones']
    non_empty = [k for k in range(m) if routes[k]]
    if not non_empty:
        return routes

    op = int(rng.integers(0, 3))

    if op == 0:
        src_k   = int(rng.choice(non_empty))
        src_idx = int(rng.integers(0, len(routes[src_k])))
        others  = [k for k in range(m) if k != src_k]
        if not others:
            return routes
        dst_k   = int(rng.choice(others))
        ins_pos = int(rng.integers(0, len(routes[dst_k]) + 1))
        result  = relocate(routes, src_k, src_idx, dst_k, ins_pos, instance, D)
        return result if result is not None else routes

    if op == 1:
        if len(non_empty) >= 2:
            k1, k2 = [int(x) for x in rng.choice(non_empty, 2, replace=False)]
            idx1   = int(rng.integers(0, len(routes[k1])))
            idx2   = int(rng.integers(0, len(routes[k2])))
        else:
            k1 = k2 = int(non_empty[0])
            if len(routes[k1]) < 2:
                return routes
            idx1, idx2 = [int(x) for x in rng.choice(len(routes[k1]), 2, replace=False)]
        result = swap(routes, k1, idx1, k2, idx2, instance, D)
        return result if result is not None else routes

    long_k = [k for k in range(m) if len(routes[k]) >= 2]
    if not long_k:
        return routes
    k = int(rng.choice(long_k))
    L = len(routes[k])
    i = int(rng.integers(0, L - 1))
    j = int(rng.integers(i + 1, L))
    result = two_opt(routes, k, i, j, instance, D)
    return result if result is not None else routes


# Main solver

def genetic_algorithm(
    instance,
    dist_matrix         = None,
    population_size: int   = 50,
    generations:     int   = 200,
    crossover_rate:  float = 0.8,
    mutation_rate:   float = 0.2,
    tournament_size: int   = 3,
    elite_fraction:  float = 0.1,
    time_limit:      float = 300.0,
    seed                   = None,
):
    """
    Genetic Algorithm for the Drone-Based Delivery Optimization Problem.

    Parameters
    ----------
    instance        : problem instance dict
    dist_matrix     : optional pre-computed (n+1)×(n+1) distance matrix
    population_size : number of individuals per generation  (default 50)
    generations     : maximum number of generations         (default 200)
    crossover_rate  : probability of OX crossover           (default 0.8)
    mutation_rate   : probability of mutating an offspring  (default 0.2)
    tournament_size : contestants per selection event       (default 3)
    elite_fraction  : fraction of elites carried forward    (default 0.1)
    time_limit      : wall-clock budget in seconds          (default 300)
    seed            : integer seed for reproducibility

    Returns
    -------
    dict with keys:
        routes          : list[list[int]]  — best solution found
        total_cost      : float            — best objective value
        runtime         : float            — wall-clock seconds
        history         : list[float]      — best cost recorded after each
                          generation (index 0 = initial population best)
        generations_run : int
    """
    t0  = time.perf_counter()
    rng = np.random.default_rng(seed)
    D   = (get_dist_matrix(instance)
           if dist_matrix is None
           else np.asarray(dist_matrix, dtype=float))

    n_elite = max(1, math.ceil(elite_fraction * population_size))
    n       = instance['n_customers']

    population = [_random_individual(instance, D, rng)
                  for _ in range(population_size)]
    fitnesses  = [_fitness(ind, D, n) for ind in population]

    best_idx  = int(np.argmin(fitnesses))
    best_cost = fitnesses[best_idx]
    best_sol  = [r[:] for r in population[best_idx]]
    history   = [solution_cost(best_sol, D)]   # track true cost in history

    gen = 0
    for gen in range(generations):
        if (time.perf_counter() - t0) >= time_limit:
            break

        # Elite: preserve the best n_elite individuals unchanged
        ranked  = sorted(range(population_size), key=lambda i: fitnesses[i])
        new_pop = [population[i] for i in ranked[:n_elite]]

        # Fill remaining slots via selection → crossover → mutation
        while len(new_pop) < population_size:
            p1 = _tournament_select(population, fitnesses, tournament_size, rng)
            p2 = _tournament_select(population, fitnesses, tournament_size, rng)

            if rng.random() < crossover_rate:
                child_perm = _ox_crossover(_flatten(p1, n), _flatten(p2, n), rng)
                child      = _make_individual(child_perm, instance, D)
            else:
                # Clone the fitter parent (by penalised fitness)
                child = (p1 if _fitness(p1, D, n) <= _fitness(p2, D, n) else p2)
                child = [r[:] for r in child]

            child = _mutate(child, instance, D, rng, mutation_rate)
            new_pop.append(child)

        population = new_pop
        fitnesses  = [_fitness(ind, D, n) for ind in population]

        gen_best_idx = int(np.argmin(fitnesses))
        gen_best     = fitnesses[gen_best_idx]
        if gen_best < best_cost:
            best_cost = gen_best
            best_sol  = [r[:] for r in population[gen_best_idx]]
        history.append(solution_cost(best_sol, D))   # true cost for convergence plot

    elapsed    = time.perf_counter() - t0
    true_cost  = solution_cost(best_sol, D)
    return {
        'routes'         : best_sol,
        'total_cost'     : round(true_cost, 6),
        'runtime'        : round(elapsed, 4),
        'history'        : history,
        'generations_run': gen + 1,
    }
