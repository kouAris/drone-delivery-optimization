import math

from instance_generator import arc_crosses_no_fly_zone
from utils import route_cost, route_payload


# Parameter extraction helper

def _unpack(instance):
    """Return (demands, B, W, locs, zones) from an instance dict."""
    return (
        instance['demands'],
        instance['battery_capacity'],
        instance['payload_capacity'],
        instance['locations'],
        instance.get('no_fly_zones', []),
    )


# Feasibility helpers

def _no_fly_ok(route, locs, zones):
    """True iff every arc in route (including depot legs) avoids all zones."""
    if not zones:
        return True
    path = [0] + list(route) + [0]
    for a, b in zip(path, path[1:]):
        if arc_crosses_no_fly_zone(locs[a], locs[b], zones):
            return False
    return True


def _route_ok(route, D, demands, B, W, locs, zones):
    """
    Combined feasibility check: payload, battery, and no-fly zones.

    Returns True iff all three constraints are satisfied.
    Empty routes are always feasible.
    """
    if route_payload(route, demands) > W:
        return False
    if route_cost(route, D) > B:
        return False
    return _no_fly_ok(route, locs, zones)


def route_is_feasible(route, instance, D):
    """
    Public wrapper: True iff *route* satisfies every constraint in *instance*.
    """
    demands, B, W, locs, zones = _unpack(instance)
    return _route_ok(route, D, demands, B, W, locs, zones)


def solution_cost(routes, D):
    """Sum of arc distances across all drone routes (the objective value)."""
    return sum(route_cost(r, D) for r in routes)


# Insertion-cost helper

def _insertion_delta(route, c, pos, D):
    """
    Marginal arc-distance change from inserting customer c at index *pos*.

    For an empty route the full depot round-trip cost is returned.
    For a non-empty route only the *change* (delta) in arc cost is returned:
        D[prev → c] + D[c → next] − D[prev → next]
    where prev and next default to depot (0) at the route boundaries.
    """
    if not route:
        return float(D[0][c]) + float(D[c][0])
    prev = 0 if pos == 0          else route[pos - 1]
    nxt  = 0 if pos == len(route) else route[pos]
    return float(D[prev][c]) + float(D[c][nxt]) - float(D[prev][nxt])


# Problematic-customer selection helper (used by repair)

def _most_problematic_idx(route, D, demands, B, W):
    """
    Index of the customer whose removal most relieves combined infeasibility.

    Score(i) = demands[c_i] / W  +  (dist_with − dist_without) / B

    Normalising by W and B makes payload and distance commensurable so that
    the function handles both single-constraint and dual-constraint violations
    without manual case splitting.
    """
    full_dist = route_cost(route, D)
    best_i, best_score = 0, -math.inf
    for i, c in enumerate(route):
        without    = route[:i] + route[i + 1:]
        p_gain     = demands[c] / W
        d_gain     = (full_dist - route_cost(without, D)) / B
        score      = p_gain + d_gain
        if score > best_score:
            best_score, best_i = score, i
    return best_i


# Repair

def repair(routes, instance, D):
    """
    Return a repaired copy of *routes* that satisfies all constraints.

    Algorithm
    ---------
    Phase 1 — Displacement
        While any route violates payload, battery, or no-fly constraints,
        remove the customer with the highest combined infeasibility-relief
        score (see ``_most_problematic_idx``) and queue it for reinsertion.

        No-fly violations are treated the same way: the customer whose
        removal breaks the offending arc (the one at or adjacent to the
        violation) is displaced.

    Phase 2 — Reinsertion
        For each displaced customer, search every position in every
        existing route.  Insert at the cheapest feasible position
        (minimum delta-distance).  If no existing position is feasible,
        try the remaining empty routes (idle drones).  Customers that
        cannot be placed in any route are left unvisited — the caller
        should check the result with ``is_solution_feasible``.

    Parameters
    ----------
    routes   : list of m route-lists  (not modified in-place)
    instance : problem instance dict
    D        : (n+1) × (n+1) numpy distance matrix

    Returns
    -------
    list[list[int]] — a new list of route-lists with repairs applied.
    """
    demands, B, W, locs, zones = _unpack(instance)

    routes    = [r[:] for r in routes]   # copy every route
    displaced = []

    changed = True
    while changed:
        changed = False
        for k in range(len(routes)):
            while (routes[k] and
                   not _route_ok(routes[k], D, demands, B, W, locs, zones)):
                idx = _most_problematic_idx(routes[k], D, demands, B, W)
                displaced.append(routes[k].pop(idx))
                changed = True

    for c in displaced:
        best_k, best_pos, best_delta = -1, -1, math.inf

        for k in range(len(routes)):
            for pos in range(len(routes[k]) + 1):
                candidate = routes[k][:pos] + [c] + routes[k][pos:]
                if _route_ok(candidate, D, demands, B, W, locs, zones):
                    delta = _insertion_delta(routes[k], c, pos, D)
                    if delta < best_delta:
                        best_delta        = delta
                        best_k, best_pos  = k, pos

        if best_k >= 0:
            routes[best_k].insert(best_pos, c)
        # else: customer unserviceable — caller detects via feasibility check

    return routes


# Neighbourhood operator: relocate

def relocate(routes, src_k, src_idx, dst_k, ins_pos, instance, D):
    """
    Move routes[src_k][src_idx] to position *ins_pos* in routes[dst_k].

    Parameters
    ----------
    src_k   : source drone index
    src_idx : position of the customer to move within routes[src_k]
    dst_k   : destination drone index  (must differ from src_k)
    ins_pos : insertion position in routes[dst_k]  (0 = prepend, len = append)
              The position is relative to dst_k *before* the customer is
              removed from src_k, i.e. relative to the unchanged dst_k.

    Returns
    -------
    New list-of-routes (copy) if both affected routes remain feasible,
    else None.

    Raises
    ------
    ValueError if src_k == dst_k.  Use two_opt for within-route
    repositioning.
    """
    if src_k == dst_k:
        raise ValueError(
            "relocate requires src_k != dst_k; "
            "use two_opt for within-route repositioning"
        )

    demands, B, W, locs, zones = _unpack(instance)

    c          = routes[src_k][src_idx]
    new_routes = [r[:] for r in routes]
    new_routes[src_k].pop(src_idx)
    new_routes[dst_k].insert(ins_pos, c)

    if not _route_ok(new_routes[src_k], D, demands, B, W, locs, zones):
        return None
    if not _route_ok(new_routes[dst_k], D, demands, B, W, locs, zones):
        return None
    return new_routes


# Neighbourhood operator: swap

def swap(routes, k1, idx1, k2, idx2, instance, D):
    """
    Exchange routes[k1][idx1] with routes[k2][idx2].

    k1 and k2 may be equal (within-route position swap) or different
    (cross-route exchange).

    Returns
    -------
    New list-of-routes (copy) if all affected routes remain feasible,
    else None.
    """
    demands, B, W, locs, zones = _unpack(instance)

    new_routes            = [r[:] for r in routes]
    c1, c2                = new_routes[k1][idx1], new_routes[k2][idx2]
    new_routes[k1][idx1]  = c2
    new_routes[k2][idx2]  = c1

    for k in {k1, k2}:
        if not _route_ok(new_routes[k], D, demands, B, W, locs, zones):
            return None
    return new_routes


# Neighbourhood operator: 2-opt

def two_opt(routes, k, i, j, instance, D):
    """
    Reverse the segment routes[k][i : j+1] within drone k's route.

    This is the classical 2-opt move: it removes the two edges
        (route[i-1] → route[i])  and  (route[j] → route[j+1])
    and reconnects the path with a reversed middle segment, replacing
    them with:
        (route[i-1] → route[j])  and  (route[i] → route[j+1])
    (endpoint nodes default to depot 0 when at route boundaries).

    Parameters
    ----------
    k    : drone index
    i, j : inclusive bounds of the reversed segment  (i < j)

    Returns
    -------
    New list-of-routes (copy) if the modified route remains feasible,
    else None.

    Raises
    ------
    ValueError if i >= j.
    """
    if i >= j:
        raise ValueError(f"two_opt requires i < j (got i={i}, j={j})")

    demands, B, W, locs, zones = _unpack(instance)

    new_routes    = [r[:] for r in routes]
    seg           = new_routes[k][i : j + 1]
    new_routes[k][i : j + 1] = seg[::-1]

    if not _route_ok(new_routes[k], D, demands, B, W, locs, zones):
        return None
    return new_routes
