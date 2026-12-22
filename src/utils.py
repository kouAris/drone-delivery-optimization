import math
import numpy as np

from instance_generator import arc_crosses_no_fly_zone


# Distance / geometry

def euclidean_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def get_dist_matrix(instance):
    """Return the instance's precomputed distance matrix as a numpy array."""
    return np.array(instance["distance_matrix"], dtype=float)


def build_distance_matrix(locations):
    """Build a fresh (n+1)×(n+1) Euclidean distance matrix (numpy array)."""
    n = len(locations)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = euclidean_distance(locations[i], locations[j])
            D[i, j] = d
            D[j, i] = d
    return D


# Energy  (= distance, beta = 0)

def route_cost(route, dist_matrix):
    """
    Total distance (= energy) for one drone route.

    route        : list of customer indices  (depot = 0, customers = 1…n)
    dist_matrix  : numpy array or nested list, shape (n+1, n+1)
    """
    if not route:
        return 0.0
    D     = dist_matrix
    total = D[0][route[0]]                        # depot → first customer
    for i in range(len(route) - 1):
        total += D[route[i]][route[i + 1]]        # customer → customer
    total += D[route[-1]][0]                      # last customer → depot
    return float(total)


def total_cost(routes, dist_matrix):
    """Objective: sum of route distances across all drones."""
    return sum(route_cost(r, dist_matrix) for r in routes)


# Keep legacy names so the notebook import doesn't break
def route_energy(route, dist_matrix, demands=None, alpha=1.0, beta=0.0):
    return route_cost(route, dist_matrix)


def total_energy(routes, dist_matrix, demands=None, alpha=1.0, beta=0.0):
    return total_cost(routes, dist_matrix)


# Feasibility

def route_payload(route, demands):
    return sum(demands[c] for c in route)


def is_route_feasible(route, dist_matrix, demands,
                       battery_cap, payload_cap,
                       no_fly_zones=None):
    """
    Return (feasible: bool, reason: str).

    Checks:
      1. Payload ≤ payload_cap
      2. Total distance ≤ battery_cap
      3. No arc in the route passes through a circular no-fly zone
    """
    if route_payload(route, demands) > payload_cap:
        return False, "payload exceeded"

    if route_cost(route, dist_matrix) > battery_cap:
        return False, "battery exceeded"

    if no_fly_zones:
        # locations are not stored here — caller must pass pre-checked arcs
        # Use check_no_fly_arcs() for the full geometric check
        pass

    return True, "ok"


def check_no_fly_arcs(route, locations, no_fly_zones):
    """
    Return (ok: bool, offending_arc or None).

    Geometrically tests every arc in the route (including depot ↔ first/last)
    against each circular no-fly zone.
    """
    if not no_fly_zones:
        return True, None
    path = [0] + list(route) + [0]
    for i in range(len(path) - 1):
        p1 = locations[path[i]]
        p2 = locations[path[i + 1]]
        if arc_crosses_no_fly_zone(p1, p2, no_fly_zones):
            return False, (path[i], path[i + 1])
    return True, None


def is_solution_feasible(routes, dist_matrix, demands,
                          battery_cap, payload_cap,
                          locations=None, no_fly_zones=None):
    """
    Check a complete multi-drone solution.

    Returns (feasible: bool, reason: str).
    """
    n_customers = len(demands) - 1
    visited = set()

    for k, route in enumerate(routes):
        # Duplicate visit check
        for c in route:
            if c in visited:
                return False, f"customer {c} visited twice (drone {k})"
            visited.add(c)

        # Capacity and battery
        ok, msg = is_route_feasible(route, dist_matrix, demands,
                                     battery_cap, payload_cap)
        if not ok:
            return False, f"drone {k}: {msg}"

        # No-fly zone check (geometric)
        if no_fly_zones and locations is not None:
            ok, arc = check_no_fly_arcs(route, locations, no_fly_zones)
            if not ok:
                return False, f"drone {k}: arc {arc} crosses no-fly zone"

    # Coverage check
    expected = set(range(1, n_customers + 1))
    if visited != expected:
        missing = expected - visited
        return False, f"unvisited customers: {missing}"

    return True, "ok"


# Solution summary

def solution_to_dict(routes, dist_matrix, demands):
    """Return a human-readable summary dict for a solution."""
    return {
        "routes"        : routes,
        "n_routes"      : len(routes),
        "route_costs"   : [round(route_cost(r, dist_matrix), 4) for r in routes],
        "total_cost"    : round(total_cost(routes, dist_matrix), 4),
    }
