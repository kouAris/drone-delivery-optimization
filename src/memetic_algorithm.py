import math
import time

import numpy as np

from utils import get_dist_matrix, route_cost
from instance_generator import arc_crosses_no_fly_zone
from operators import repair, relocate, swap, two_opt, solution_cost
from genetic_algorithm import (
    _unpack, _route_ok, _greedy_split, _ox_crossover,
    _flatten, _make_individual, _random_individual,
    _fitness, _tournament_select, _mutate, _MISS_PENALTY,
)


# SA local search (inner loop, extracted for use inside the MA)

def _sa_local_search(routes, instance, D, rng, T0, alpha, max_iter):
    """
    Run a short SA from *routes* and return the best solution found.

    Parameters
    ----------
    routes   : starting solution (list of m route-lists)
    instance : problem instance dict
    D        : distance matrix (numpy array)
    rng      : numpy Generator
    T0       : initial temperature
    alpha    : geometric cooling factor (applied every iteration)
    max_iter : maximum number of SA iterations

    Returns
    -------
    list of m route-lists — best solution found during the local search
    """
    m = instance['n_drones']

    curr_routes = [r[:] for r in routes]
    curr_cost   = solution_cost(curr_routes, D)
    best_routes = [r[:] for r in curr_routes]
    best_cost   = curr_cost
    T = T0

    for _ in range(max_iter):
        if T < 1e-6:
            break

        op        = int(rng.integers(0, 3))
        candidate = None
        non_empty = [k for k in range(m) if curr_routes[k]]
        if not non_empty:
            break

        if op == 0:                                        # relocate
            src_k   = int(rng.choice(non_empty))
            src_idx = int(rng.integers(0, len(curr_routes[src_k])))
            others  = [k for k in range(m) if k != src_k]
            if others:
                dst_k   = int(rng.choice(others))
                ins_pos = int(rng.integers(0, len(curr_routes[dst_k]) + 1))
                candidate = relocate(curr_routes, src_k, src_idx,
                                     dst_k, ins_pos, instance, D)

        elif op == 1:                                      # swap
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

        else:                                              # two_opt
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

    return best_routes


# Main solver

def memetic_algorithm(
    instance,
    dist_matrix          = None,
    population_size: int   = 20,
    generations:     int   = 80,
    crossover_rate:  float = 0.8,
    mutation_rate:   float = 0.15,
    tournament_size: int   = 3,
    elite_fraction:  float = 0.1,
    sa_iterations:   int   = 30,
    sa_fraction:     float = 0.5,
    sa_T0:           float = 200.0,
    sa_alpha:        float = 0.98,
    time_limit:      float = 300.0,
    seed                   = None,
):
    """
    Memetic Algorithm (GA + SA) for the Drone-Based Delivery Optimization Problem.

    Parameters
    ----------
    instance        : problem instance dict
    dist_matrix     : optional pre-computed (n+1)×(n+1) distance matrix
    population_size : individuals per generation              (default 20)
    generations     : maximum generations                     (default 80)
    crossover_rate  : probability of OX crossover             (default 0.8)
    mutation_rate   : probability of random mutation per offspring (default 0.15)
    tournament_size : contestants per selection event         (default 3)
    elite_fraction  : fraction of elites carried unchanged    (default 0.1)
    sa_iterations   : SA local-search steps per offspring     (default 30)
    sa_fraction     : fraction of offspring that receive SA refinement (default 0.5)
    sa_T0           : SA initial temperature                  (default 200.0)
    sa_alpha        : SA geometric cooling rate               (default 0.98)
    time_limit      : wall-clock budget in seconds            (default 300)
    seed            : integer seed for reproducibility

    Returns
    -------
    dict with keys:
        routes          : list[list[int]]  — best solution found
        total_cost      : float            — best objective value
        runtime         : float            — wall-clock seconds
        history         : list[float]      — best cost per generation
        generations_run : int
    """
    t0  = time.perf_counter()
    rng = np.random.default_rng(seed)
    D   = (get_dist_matrix(instance)
           if dist_matrix is None
           else np.asarray(dist_matrix, dtype=float))

    n_elite = max(1, math.ceil(elite_fraction * population_size))
    n       = instance['n_customers']

    # Plain random + repair — same as GA.  SA refinement is reserved for
    # offspring so the per-generation overhead stays proportional to
    # (population_size - n_elite) * sa_iterations, not population_size * sa_iterations.
    population = [_random_individual(instance, D, rng)
                  for _ in range(population_size)]

    fitnesses = [_fitness(ind, D, n) for ind in population]

    best_idx  = int(np.argmin(fitnesses))
    best_cost = fitnesses[best_idx]
    best_sol  = [r[:] for r in population[best_idx]]
    history   = [solution_cost(best_sol, D)]

    gen = 0
    for gen in range(generations):
        if (time.perf_counter() - t0) >= time_limit:
            break

        # Elites carried unchanged
        ranked  = sorted(range(population_size), key=lambda i: fitnesses[i])
        new_pop = [population[i] for i in ranked[:n_elite]]

        # Breed remaining slots
        while len(new_pop) < population_size:
            p1 = _tournament_select(population, fitnesses, tournament_size, rng)
            p2 = _tournament_select(population, fitnesses, tournament_size, rng)

            if rng.random() < crossover_rate:
                child_perm = _ox_crossover(_flatten(p1, n), _flatten(p2, n), rng)
                child      = _make_individual(child_perm, instance, D)
            else:
                child = (p1 if _fitness(p1, D, n) <= _fitness(p2, D, n) else p2)
                child = [r[:] for r in child]

            # SA local refinement applied to sa_fraction of offspring
            if rng.random() < sa_fraction:
                child = _sa_local_search(child, instance, D, rng,
                                         sa_T0, sa_alpha, sa_iterations)

            # Light random mutation after SA to maintain diversity
            child = _mutate(child, instance, D, rng, mutation_rate)
            new_pop.append(child)

        population = new_pop
        fitnesses  = [_fitness(ind, D, n) for ind in population]

        gen_best_idx = int(np.argmin(fitnesses))
        gen_best     = fitnesses[gen_best_idx]
        if gen_best < best_cost:
            best_cost = gen_best
            best_sol  = [r[:] for r in population[gen_best_idx]]
        history.append(solution_cost(best_sol, D))

    elapsed   = time.perf_counter() - t0
    true_cost = solution_cost(best_sol, D)
    return {
        'routes'         : best_sol,
        'total_cost'     : round(true_cost, 6),
        'runtime'        : round(elapsed, 4),
        'history'        : history,
        'generations_run': gen + 1,
    }
