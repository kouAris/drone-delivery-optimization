import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from utils import route_cost, total_cost

# Colour palette for up to 10 drones / methods
_PALETTE = [
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
    "#ff7f00", "#a65628", "#f781bf", "#999999",
    "#1b9e77", "#d95f02",
]

# Marker style for exact vs heuristic methods
_EXACT_METHODS = {"milp", "bnb", "b&b", "exact"}


# Internal helpers

def _draw_no_fly_zones(ax, instance):
    """Overlay circular no-fly zones on *ax*."""
    for i, zone in enumerate(instance.get("no_fly_zones", [])):
        cx, cy = zone["center"]
        r      = zone["radius"]
        ax.add_patch(
            plt.Circle((cx, cy), r,
                        color="#cc0000", alpha=0.15, zorder=3)
        )
        ax.add_patch(
            plt.Circle((cx, cy), r,
                        fill=False, edgecolor="#cc0000",
                        linewidth=1.5, linestyle="--", zorder=4)
        )
        ax.annotate(
            f"NFZ {i + 1}", (cx, cy),
            ha="center", va="center",
            fontsize=7, color="#990000", zorder=5,
        )


def _draw_base_map(ax, instance):
    """Draw depot, customers, and no-fly zones on *ax*."""
    locs = instance["locations"]

    # Depot
    ax.scatter(*locs[0], s=260, c="black", marker="s", zorder=6, label="Depot")

    # Customers
    xs = [l[0] for l in locs[1:]]
    ys = [l[1] for l in locs[1:]]
    ax.scatter(xs, ys, s=70, c="steelblue", zorder=5, label="Customers")
    for i, (x, y) in enumerate(zip(xs, ys), start=1):
        ax.annotate(str(i), (x, y),
                    textcoords="offset points", xytext=(5, 3), fontsize=8)

    # No-fly zones
    _draw_no_fly_zones(ax, instance)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)


# plot_instance

def plot_instance(instance, ax=None, show=True, title=None):
    """
    Show depot, customers, and circular no-fly zones on a 2-D map.

    Parameters
    ----------
    instance : problem instance dict
    ax       : existing Axes to draw on (created if None)
    show     : call plt.show() when True
    title    : figure title; defaults to a summary string

    Returns
    -------
    matplotlib Axes
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))

    if title is None:
        nzones = len(instance.get("no_fly_zones", []))
        title  = (f"Instance  n={instance['n_customers']}  "
                  f"m={instance['n_drones']}  zones={nzones}")

    _draw_base_map(ax, instance)

    # Legend proxy for no-fly zones
    if instance.get("no_fly_zones"):
        nfz_patch = mpatches.Patch(
            facecolor="#cc0000", alpha=0.25, edgecolor="#cc0000",
            linestyle="--", label="No-fly zone",
        )
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles + [nfz_patch], labels + ["No-fly zone"],
                  fontsize=9, loc="upper right")
    else:
        ax.legend(fontsize=9)

    ax.set_title(title, fontsize=11)
    if show:
        plt.tight_layout()
        plt.show()
    return ax


# plot_solution

def plot_solution(instance, solution, title=None, ax=None, show=True):
    """
    Draw each drone's route in a distinct colour on the instance map.

    The total route energy (sum of all arc distances) is appended to the
    title automatically.

    Parameters
    ----------
    instance : problem instance dict
    solution : list of m route-lists (customer indices, 1-based)
    title    : base title string (energy appended automatically)
    ax       : existing Axes to draw on (created if None)
    show     : call plt.show() when True

    Returns
    -------
    matplotlib Axes
    """
    from utils import get_dist_matrix
    D      = get_dist_matrix(instance)
    energy = total_cost(solution, D)

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))

    if title is None:
        title = "Drone Routes"
    title = f"{title}  (energy = {energy:.2f})"

    _draw_base_map(ax, instance)
    locs = instance["locations"]

    # Draw routes
    route_patches = []
    for k, route in enumerate(solution):
        if not route:
            continue
        color = _PALETTE[k % len(_PALETTE)]
        path  = [0] + list(route) + [0]
        xs    = [locs[i][0] for i in path]
        ys    = [locs[i][1] for i in path]
        line, = ax.plot(xs, ys, "-o", color=color, lw=2.0, ms=5, zorder=7)
        dist  = route_cost(route, D)
        route_patches.append(
            mpatches.Patch(color=color,
                           label=f"Drone {k + 1}  ({len(route)} stops, "
                                 f"dist={dist:.1f})")
        )

    # Legend: depot + customers + routes + no-fly zones
    base_handles, base_labels = ax.get_legend_handles_labels()
    extra = route_patches
    if instance.get("no_fly_zones"):
        extra += [mpatches.Patch(
            facecolor="#cc0000", alpha=0.25, edgecolor="#cc0000",
            linestyle="--", label="No-fly zone",
        )]
    ax.legend(handles=base_handles + extra,
              labels=base_labels + [p.get_label() for p in extra],
              fontsize=8, loc="upper right")

    ax.set_title(title, fontsize=11)
    if show:
        plt.tight_layout()
        plt.show()
    return ax


# Backward-compatible alias
def plot_routes(instance, routes, title="Drone Routes",
                ax=None, show=True, obj_value=None):
    """Backward-compatible alias for plot_solution."""
    if obj_value is not None:
        title = f"{title}  (energy = {obj_value:.2f})"
        # pass a dummy title and suppress auto-append in plot_solution
        from utils import get_dist_matrix
        D      = get_dist_matrix(instance)
        energy = total_cost(routes, D)
        # Build the axes directly so we don't double-append the energy
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 8))
        _draw_base_map(ax, instance)
        locs = instance["locations"]
        for k, route in enumerate(routes):
            if not route:
                continue
            color = _PALETTE[k % len(_PALETTE)]
            path  = [0] + list(route) + [0]
            xs    = [locs[i][0] for i in path]
            ys    = [locs[i][1] for i in path]
            ax.plot(xs, ys, "-o", color=color, lw=2.0, ms=5,
                    label=f"Drone {k + 1} ({len(route)} stops)", zorder=7)
        handles, labels = ax.get_legend_handles_labels()
        if instance.get("no_fly_zones"):
            nfz = mpatches.Patch(
                facecolor="#cc0000", alpha=0.25, edgecolor="#cc0000",
                linestyle="--", label="No-fly zone",
            )
            handles += [nfz]; labels += ["No-fly zone"]
        ax.legend(handles=handles, labels=labels, fontsize=8)
        ax.set_title(title, fontsize=11)
        if show:
            plt.tight_layout(); plt.show()
        return ax
    return plot_solution(instance, routes, title=title, ax=ax, show=show)


# plot_convergence

def plot_convergence(histories, labels=None, title="Convergence Curve",
                     ax=None, show=True, log_scale=False):
    """
    Plot best-objective vs. iteration/generation.

    Parameters
    ----------
    histories : flat list of floats  (single method)
                OR list of lists of floats  (multiple methods)
    labels    : str  (single method name)
                OR list of str  (one per method)
                Defaults to "Method 1", "Method 2", … when None.
    title     : figure title
    log_scale : use log scale on the y-axis

    Returns
    -------
    matplotlib Axes
    """
    if histories and not isinstance(histories[0], (list, np.ndarray)):
        histories = [histories]                 # wrap single history

    if isinstance(labels, str):
        labels = [labels]                       # wrap single label
    if labels is None:
        labels = [f"Method {i + 1}" for i in range(len(histories))]

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    for hist, label, color in zip(histories, labels, _PALETTE):
        xs = list(range(len(hist)))
        ax.plot(xs, hist, label=label, color=color, lw=2.0)
        # Mark the final best with a dot
        ax.scatter(xs[-1], hist[-1], color=color, s=50, zorder=5)

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Iteration / Generation")
    ax.set_ylabel("Best Objective (Total Energy)")
    if log_scale:
        ax.set_yscale("log")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    if show:
        plt.tight_layout()
        plt.show()
    return ax


# plot_comparison  (new — mean / min / max per instance)

def plot_comparison(results_dict, instance_labels=None, title=None,
                    ax=None, show=True):
    """
    Grouped bar chart comparing methods across instances.

    Parameters
    ----------
    results_dict : dict mapping method name to a list of per-instance
                   tuples.  Two tuple formats are accepted:

                   2-tuple  (cost, runtime)
                       Plain bars, no error indicators.

                   4-tuple  (mean_cost, min_cost, max_cost, runtime)
                       Bar height = mean_cost; error whiskers show
                       [min_cost, max_cost] across N independent runs.

    instance_labels : list of x-tick labels (e.g. ["n=5", "n=7", ...]).
                      Defaults to "I0", "I1", …

    title           : figure title.

    Returns
    -------
    matplotlib Axes

    Example
    -------
    results_dict = {
        "GA": [(291.2, 285.0, 298.4, 1.2),  # n=5: mean, min, max, runtime
               (310.5, 302.1, 318.9, 1.8)], # n=7
        "SA": [(289.8, 289.8, 289.8, 0.04),
               (308.3, 308.3, 308.3, 0.05)],
    }
    plot_comparison(results_dict, instance_labels=["n=5", "n=7"])
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(13, 5))

    methods   = list(results_dict.keys())
    n_methods = len(methods)
    n_inst    = max(len(v) for v in results_dict.values())

    if instance_labels is None:
        instance_labels = [f"I{i}" for i in range(n_inst)]

    width = 0.75 / n_methods
    x     = np.arange(n_inst)

    for i, (method, color) in enumerate(zip(methods, _PALETTE)):
        data     = results_dict[method]
        offsets  = x + (i - (n_methods - 1) / 2) * width

        # Detect tuple format
        if data and len(data[0]) == 4:
            means   = np.array([t[0] for t in data], dtype=float)
            mins    = np.array([t[1] for t in data], dtype=float)
            maxs    = np.array([t[2] for t in data], dtype=float)
            # Error bars: clip to 0 to guard against fp round-trip negatives
            raw_lo  = means - mins
            raw_hi  = maxs - means
            err_lo  = np.where(np.isnan(raw_lo) | (means == 0), 0,
                               np.maximum(0.0, raw_lo))
            err_hi  = np.where(np.isnan(raw_hi) | (means == 0), 0,
                               np.maximum(0.0, raw_hi))
            yerr    = [err_lo, err_hi]
            # Replace NaN bar heights with 0 so matplotlib doesn't choke
            plot_means = np.where(np.isnan(means), 0, means)
            is_exact = method.lower() in _EXACT_METHODS
            ax.bar(offsets, plot_means, width=width * 0.9,
                   label=method, color=color, alpha=0.80,
                   hatch="//" if is_exact else "",
                   yerr=yerr, capsize=3,
                   error_kw=dict(elinewidth=1.2, ecolor="black"))
        else:
            vals = np.array([t[0] for t in data], dtype=float)
            is_exact = method.lower() in _EXACT_METHODS
            ax.bar(offsets, vals, width=width * 0.9,
                   label=method, color=color, alpha=0.80,
                   hatch="//" if is_exact else "")

    ax.set_xticks(x)
    ax.set_xticklabels(instance_labels, fontsize=8, rotation=30, ha="right")
    ax.set_xlabel("Instance")
    ax.set_ylabel("Total Energy (route distance)")
    ax.set_title(title or "Method Comparison — Total Energy", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    if show:
        plt.tight_layout()
        plt.show()
    return ax


# plot_comparison_bar  (kept for backward compatibility)

def plot_comparison_bar(results, metric="objective",
                        instance_labels=None, title=None,
                        ax=None, show=True):
    """
    Legacy grouped bar chart for objective or runtime.

    results : dict  {method_name: [(objective, runtime), ...]}
              One tuple per instance, same order for all methods.
    metric  : "objective" or "runtime"
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 5))

    methods  = list(results.keys())
    col_idx  = 0 if metric == "objective" else 1
    y_label  = "Total Energy" if metric == "objective" else "Runtime (s)"

    n_inst  = len(next(iter(results.values())))
    x       = np.arange(n_inst)
    width   = 0.8 / len(methods)

    for i, (method, color) in enumerate(zip(methods, _PALETTE)):
        vals = [r[col_idx] for r in results[method]]
        ax.bar(x + i * width, vals, width=width,
               label=method, color=color, alpha=0.85)

    if instance_labels is None:
        instance_labels = [f"I{i}" for i in range(n_inst)]

    if title is None:
        title = f"Method Comparison — {y_label}"

    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Instance")
    ax.set_ylabel(y_label)
    ax.set_xticks(x + width * (len(methods) - 1) / 2)
    ax.set_xticklabels(instance_labels, fontsize=8, rotation=30, ha="right")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    if show:
        plt.tight_layout()
        plt.show()
    return ax


# plot_summary_table

def plot_summary_table(df, title="Summary Table", show=True):
    """Render a pandas DataFrame as a Matplotlib figure table."""
    fig, ax = plt.subplots(
        figsize=(max(8, len(df.columns) * 1.5),
                 max(3, len(df) * 0.45 + 1))
    )
    ax.axis("off")
    tbl = ax.table(
        cellText  = df.values,
        colLabels = df.columns,
        rowLabels = df.index,
        loc       = "center",
        cellLoc   = "center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.auto_set_column_width(list(range(len(df.columns))))
    ax.set_title(title, pad=12, fontsize=11, fontweight="bold")
    if show:
        plt.tight_layout()
        plt.show()
    return ax
