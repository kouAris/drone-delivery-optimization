import json
import math
import os

import numpy as np


# Geometry helpers

def _euclidean(p, q):
    return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)


def _build_dist_matrix(locations):
    """Return an (n+1) × (n+1) Euclidean distance matrix as a nested list."""
    n = len(locations)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = _euclidean(locations[i], locations[j])
            D[i][j] = d
            D[j][i] = d
    return D


def arc_crosses_no_fly_zone(p1, p2, zones):
    """
    Return True if the straight-line segment p1 → p2 passes through
    at least one circular no-fly zone.

    Uses the standard parametric line–circle intersection test.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    for zone in zones:
        cx, cy = zone["center"]
        r      = zone["radius"]
        fx = p1[0] - cx
        fy = p1[1] - cy
        a  = dx * dx + dy * dy
        if a == 0.0:          # p1 == p2
            if math.sqrt(fx*fx + fy*fy) < r:
                return True
            continue
        b  = 2.0 * (fx * dx + fy * dy)
        c  = fx * fx + fy * fy - r * r
        disc = b * b - 4.0 * a * c
        if disc < 0:
            continue          # segment misses the circle entirely
        sq   = math.sqrt(disc)
        t1   = (-b - sq) / (2.0 * a)
        t2   = (-b + sq) / (2.0 * a)
        # Intersection exists if either root is in [0, 1] or segment is inside
        if (0.0 <= t1 <= 1.0) or (0.0 <= t2 <= 1.0) or (t1 < 0.0 < t2 and t2 > 1.0):
            return True
    return False


# Core generator

GRID_SIZE       = 100.0
DEPOT           = [50.0, 50.0]

N_FLY_ZONES_MIN = 1
N_FLY_ZONES_MAX = 3
ZONE_RADIUS_MIN = 3.0
ZONE_RADIUS_MAX = 8.0


def generate_instance(n_customers, n_drones, seed):
    """
    Generate one random DVRP instance.

    Parameters
    ----------
    n_customers : int   — number of delivery customers (excluding depot)
    n_drones    : int   — number of available drones
    seed        : int   — random seed for full reproducibility

    Returns
    -------
    dict with the following keys:
        n_customers, n_drones, seed
        depot            : [x, y]
        locations        : list of [x, y]  (index 0 = depot)
        demands          : list of floats  (index 0 = 0.0)
        battery_capacity : float  — max total distance per drone route
        payload_capacity : float  — max total weight per drone route
        no_fly_zones     : list of {"center": [x,y], "radius": r}
        distance_matrix  : (n+1)×(n+1) nested list of floats
        grid_size        : 100.0
        energy_model     : "distance"  (energy = distance, beta=0)
    """
    rng = np.random.default_rng(seed)

    depot = DEPOT[:]

    # Battery capacity — scaled with n/m so that a balanced split of
    # customers across drones fits within range.
    # Estimate: expected nearest-neighbour tour for n/m points on a
    # 100×100 grid ≈ 0.7 * sqrt((n/m) * grid_area).  A 1.8× safety
    # margin ensures the greedy construction can always serve everyone.
    expected_tour = 0.7 * math.sqrt((n_customers / n_drones) * GRID_SIZE ** 2)
    b_min = max(150.0, expected_tour * 2.2)
    battery_capacity = float(rng.uniform(b_min, b_min * 1.4))

    # No-fly zones — generated BEFORE customers so customer placement
    # can reject positions that fall inside a zone.
    # Centres are kept at least 10 units from the depot so the depot
    # itself is always reachable.
    n_zones   = int(rng.integers(N_FLY_ZONES_MIN, N_FLY_ZONES_MAX + 1))
    no_fly_zones = []
    attempts  = 0
    while len(no_fly_zones) < n_zones and attempts < 200:
        attempts += 1
        cx = float(rng.uniform(5.0, GRID_SIZE - 5.0))
        cy = float(rng.uniform(5.0, GRID_SIZE - 5.0))
        r  = float(rng.uniform(ZONE_RADIUS_MIN, ZONE_RADIUS_MAX))
        # Reject zones that engulf the depot
        if _euclidean([cx, cy], DEPOT) < r + 10.0:
            continue
        no_fly_zones.append({"center": [cx, cy], "radius": r})

    # Locations — depot at centre, customers scattered over the grid.
    # Reject any candidate position that falls inside a no-fly zone so
    # that every delivery point is always reachable.
    def _in_any_zone(point):
        return any(
            _euclidean(point, z["center"]) <= z["radius"]
            for z in no_fly_zones
        )

    customers = []
    attempts  = 0
    while len(customers) < n_customers and attempts < 10_000:
        attempts += 1
        cx = float(rng.uniform(0.0, GRID_SIZE))
        cy = float(rng.uniform(0.0, GRID_SIZE))
        if not _in_any_zone([cx, cy]):
            customers.append([cx, cy])
    locations = [depot] + customers          # index 0 = depot

    # Demands — uniform in [1, 10], depot demand = 0
    demands = [0.0] + [float(rng.uniform(1.0, 10.0)) for _ in range(n_customers)]

    # Payload capacity — derived from actual demands to guarantee
    # fleet feasibility: m * W >= total_demand (necessary condition).
    # W is drawn in [W_min, 1.5 * W_min] where W_min is the tightest
    # value that still allows all customers to be served collectively.
    # The 1.5× headroom gives solvers route flexibility.
    total_demand = sum(demands[1:])
    max_single   = max(demands[1:]) if n_customers > 0 else 1.0
    # Per-drone minimum: cover fair share of total demand, and at least
    # the heaviest single customer (so no customer is individually infeasible)
    w_min = max(max_single, total_demand / n_drones)
    payload_capacity = float(rng.uniform(w_min, w_min * 1.5))

    # Distance matrix  (pure Euclidean — energy = distance)
    distance_matrix = _build_dist_matrix(locations)

    return {
        "n_customers"     : n_customers,
        "n_drones"        : n_drones,
        "seed"            : seed,
        "grid_size"       : GRID_SIZE,
        "energy_model"    : "distance",       # energy = distance (beta = 0)
        "depot"           : depot,
        "locations"       : locations,
        "demands"         : demands,
        "battery_capacity": battery_capacity,
        "payload_capacity": payload_capacity,
        "no_fly_zones"    : no_fly_zones,
        "distance_matrix" : distance_matrix,
    }


# Benchmark suite  (10 instances, n = 5 … 30)

BENCHMARK_SIZES = [5, 7, 10, 12, 15, 17, 20, 22, 25, 30]


def generate_benchmark_suite(sizes=None, n_drones=3, save_dir="data"):
    """
    Generate 10 benchmark instances and save each as a JSON file.

    Parameters
    ----------
    sizes    : list of int  (customer counts).  Defaults to BENCHMARK_SIZES.
    n_drones : int          — drones for every instance.
    save_dir : str          — output directory.

    Returns
    -------
    list of instance dicts  (same objects written to disk).
    """
    if sizes is None:
        sizes = BENCHMARK_SIZES

    os.makedirs(save_dir, exist_ok=True)
    instances = []

    print(f"Generating {len(sizes)} instances -> '{save_dir}/'")
    print(f"{'ID':>4}  {'Name':<28}  {'n':>4}  {'Battery':>9}  {'Payload':>9}  {'Zones':>5}")
    print("-" * 68)

    for idx, n in enumerate(sizes):
        inst = generate_instance(n_customers=n, n_drones=n_drones, seed=idx)
        inst["instance_id"] = idx
        inst["name"]        = f"instance_{idx:02d}_n{n:03d}"

        path = os.path.join(save_dir, f"{inst['name']}.json")
        _save_instance(inst, path)
        instances.append(inst)

        print(f"{idx:>4}  {inst['name']:<28}  {n:>4}  "
              f"{inst['battery_capacity']:>9.2f}  "
              f"{inst['payload_capacity']:>9.2f}  "
              f"{len(inst['no_fly_zones']):>5}")

    print(f"\nDone: {len(instances)} instances saved.")
    return instances


# I/O helpers

def _save_instance(inst, path):
    """Serialise instance to JSON (distance_matrix stored as nested list)."""
    with open(path, "w") as fh:
        json.dump(inst, fh, indent=2)


def save_instance(inst, path):
    _save_instance(inst, path)


def load_instance(path):
    """Load an instance from JSON and restore list-of-list distance matrix."""
    with open(path) as fh:
        data = json.load(fh)
    # Ensure locations are plain lists (not nested tuples)
    data["locations"] = [list(loc) for loc in data["locations"]]
    return data


def load_all_instances(directory="data"):
    """Load all JSON instances from a directory, sorted by file name."""
    paths = sorted(
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.endswith(".json")
    )
    return [load_instance(p) for p in paths]
