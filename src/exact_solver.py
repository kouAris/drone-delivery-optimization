import math
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from instance_generator import arc_crosses_no_fly_zone
from utils import get_dist_matrix


# Result container

@dataclass
class BnBResult:
    """
    Structured return value from branch_and_bound().

    Supports both attribute access (result.total_cost) and dict-style access
    (result['total_cost']) so it is backward-compatible with code that treated
    the old dict return value as a mapping.
    """
    status:             str
    routes:             List[List[int]]
    total_cost:         Optional[float]
    runtime:            float
    nodes_explored:     int
    nodes_pruned_lb:    int
    nodes_pruned_feas:  int

    # Convenience

    @property
    def pruning_rate(self) -> float:
        """
        Fraction of all nodes that were pruned (by LB or by feasibility).
        Ranges from 0.0 (no pruning) to 1.0 (all nodes pruned immediately).
        """
        total = self.nodes_explored + self.nodes_pruned_lb + self.nodes_pruned_feas
        if total == 0:
            return 0.0
        return (self.nodes_pruned_lb + self.nodes_pruned_feas) / total

    @property
    def total_nodes(self) -> int:
        """Total nodes generated (explored + pruned)."""
        return self.nodes_explored + self.nodes_pruned_lb + self.nodes_pruned_feas

    # Dict-style access for backward compatibility

    def __getitem__(self, key: str):
        return getattr(self, key)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    # Display

    def __str__(self) -> str:
        return (
            f"BnBResult("
            f"status='{self.status}', "
            f"cost={self.total_cost}, "
            f"runtime={self.runtime:.4f}s, "
            f"nodes_explored={self.nodes_explored:,}, "
            f"pruned_lb={self.nodes_pruned_lb:,}, "
            f"pruned_feas={self.nodes_pruned_feas:,}, "
            f"pruning_rate={self.pruning_rate:.1%})"
        )

    def summary(self) -> str:
        """Multi-line human-readable summary."""
        lines = [
            f"  Status           : {self.status}",
            f"  Total cost       : {self.total_cost}",
            f"  Runtime          : {self.runtime:.4f} s",
            f"  Nodes explored   : {self.nodes_explored:>12,}",
            f"  Pruned by LB     : {self.nodes_pruned_lb:>12,}",
            f"  Pruned by feas.  : {self.nodes_pruned_feas:>12,}",
            f"  Total nodes gen. : {self.total_nodes:>12,}",
            f"  Pruning rate     : {self.pruning_rate:.1%}",
            f"  Routes           : {self.routes}",
        ]
        return "\n".join(lines)


# Lower bound

def _greedy_nn_lb(D, m: int, ends: list, pdists: list,
                  remaining: list) -> float:
    """
    Greedy nearest-neighbour relaxation lower bound.

    Parameters
    ----------
    D         : (n+1)×(n+1) distance matrix (numpy array)
    m         : number of drones
    ends      : current last node for each route  (list of m ints, 0 = depot)
    pdists    : accumulated arc distance per route (NOT including depot return)
    remaining : list of unassigned customer indices

    Returns
    -------
    float — a valid lower bound on the cost of any complete extension.

    Bound formula
    -------------
        LB = Σ_k (pdists[k] + D[ends[k]][0])          # tentative returns
           + Σ_{c in remaining} min_k D[ends[k]][c]    # optimistic coverage

    The first term is the cost already committed plus the cheapest way to bring
    every route back to the depot from its current end.

    The second term lower-bounds the additional cost of visiting all remaining
    customers.  It solves an independent relaxation for each customer: assign c
    to whichever route end is closest, ignoring capacity and ordering.  This is
    admissible because the true cost is at least as large.
    """
    lb = sum(pdists[k] + float(D[ends[k]][0]) for k in range(m))
    for c in remaining:
        lb += min(float(D[ends[k]][c]) for k in range(m))
    return lb


# Main solver

def branch_and_bound(instance: dict,
                     time_limit: float = 60.0,
                     dist_matrix=None) -> BnBResult:
    """
    Exact Branch-and-Bound solver for the Drone Delivery Problem.

    Parameters
    ----------
    instance    : problem instance dict.  Required keys:
                    n_customers, n_drones, demands,
                    battery_capacity, payload_capacity,
                    locations, no_fly_zones, distance_matrix.
    time_limit  : wall-clock budget in seconds (default 60).
                  Returns the best solution found so far with
                  status='time_limit' if the budget is exhausted.
    dist_matrix : optional precomputed (n+1)×(n+1) distance matrix.
                  If None, uses instance['distance_matrix'].

    Returns
    -------
    BnBResult — structured result; see class docstring.

    Notes
    -----
    * The solver is provably optimal when status == 'optimal'.
    * When status == 'time_limit', the returned solution is the best
      feasible solution found before the cutoff — it may be sub-optimal.
    * When status == 'infeasible', no feasible solution was found within
      the time limit (or the problem is genuinely infeasible).
    """
    n     = instance['n_customers']
    m     = instance['n_drones']
    D     = (get_dist_matrix(instance) if dist_matrix is None
             else np.asarray(dist_matrix, dtype=float))
    q     = instance['demands']
    B     = instance['battery_capacity']
    W     = instance['payload_capacity']
    locs  = instance['locations']
    zones = instance.get('no_fly_zones', [])

    t0 = time.perf_counter()

    # Branching order: decreasing demand.
    # Reason: high-demand customers are harder to fit into any route.
    # Placing them first in the tree maximises early feasibility pruning
    # (P2–P4), shrinking the effective branching factor near the root.
    order = sorted(range(1, n + 1), key=lambda c: -q[c])

    # Global best solution (updated in-place by the DFS)
    best_cost   = math.inf
    best_routes = None

    # Pruning counters
    n_explored    = 0
    n_pruned_lb   = 0
    n_pruned_feas = 0

    # DFS stack.  Each frame is:
    #
    #   (depth, routes, ends, pdists, weights)
    #
    #   depth   : index into `order`.  Customers order[:depth] are assigned.
    #   routes  : list of m lists of customer indices.
    #   ends    : last node on each route (0 = depot for empty routes).
    #   pdists  : partial arc distance per route (depot return NOT included).
    #   weights : accumulated payload per route.
    stack: list = [(
        0,
        [[] for _ in range(m)],  # routes
        [0] * m,                  # ends (all at depot initially)
        [0.0] * m,                # pdists
        [0.0] * m,                # weights
    )]

    while stack:
        if (time.perf_counter() - t0) >= time_limit:
            break

        depth, routes, ends, pdists, weights = stack.pop()
        n_explored += 1

        if depth == n:
            # Check return arcs (end_k → depot) for no-fly violations.
            # Battery is already guaranteed by (P3) during expansion.
            ok = True
            if zones:
                for k in range(m):
                    if routes[k] and arc_crosses_no_fly_zone(
                            locs[ends[k]], locs[0], zones):
                        ok = False
                        n_pruned_feas += 1
                        break
            if ok:
                cost = float(
                    sum(pdists[k] + float(D[ends[k]][0]) for k in range(m))
                )
                if cost < best_cost:
                    best_cost   = cost
                    best_routes = [r[:] for r in routes]
            continue

        remaining = order[depth:]
        lb = _greedy_nn_lb(D, m, ends, pdists, remaining)
        if lb >= best_cost:
            n_pruned_lb += 1
            continue

        c = order[depth]   # next customer to assign

        seen_empty = False   # symmetry flag (P5)

        for k in range(m):
            # (P5) All empty routes are identical: expand only the first.
            if not routes[k]:
                if seen_empty:
                    continue
                seen_empty = True

            # (P2) Payload capacity
            if weights[k] + q[c] > W:
                n_pruned_feas += 1
                continue

            # (P3) Battery capacity: partial dist + arc + return to depot
            arc = float(D[ends[k]][c])
            if pdists[k] + arc + float(D[c][0]) > B:
                n_pruned_feas += 1
                continue

            # (P4) No-fly zone on arc ends[k] → c
            if zones and arc_crosses_no_fly_zone(locs[ends[k]], locs[c], zones):
                n_pruned_feas += 1
                continue

            # Build child state  (copy only the objects that change)
            nr   = [r[:] for r in routes]; nr[k].append(c)
            ne   = list(ends);   ne[k]   = c
            npd  = list(pdists); npd[k]  = pdists[k] + arc
            nwt  = list(weights); nwt[k] = weights[k] + q[c]

            stack.append((depth + 1, nr, ne, npd, nwt))

    elapsed   = time.perf_counter() - t0
    timed_out = elapsed >= time_limit

    return BnBResult(
        status            = ('time_limit'  if timed_out else
                             'infeasible'  if best_routes is None else
                             'optimal'),
        routes            = best_routes or [],
        total_cost        = round(best_cost, 6) if best_routes else None,
        runtime           = round(elapsed, 4),
        nodes_explored    = n_explored,
        nodes_pruned_lb   = n_pruned_lb,
        nodes_pruned_feas = n_pruned_feas,
    )
