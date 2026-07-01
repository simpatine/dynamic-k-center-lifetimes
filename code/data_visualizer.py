"""
data_visualizer.py -- unified plotting for the dynamic k-center benchmark suite.

Usage examples:

    from data_visualizer import plot

    # Average update time vs k (replaces plot_over_k)
    plot(x="k", metric="avg_update_ns")

    # Total update time vs n (replaces plot_over_n)
    plot(x="n", metric="total_update_ns")

    # Total update time vs max_n_active (replaces plot_over_nmax)
    plot(x="max_n_active", metric="total_update_ns")

    # Peak memory vs n, only for specific algorithms and parameters
    plot(x="n", metric="peak_rss_kb", algos=["ours2eps", "sozio"],
         filters={"eps": 0.5, "d": 10}, logy=True)

    # Grid of subplots with variance bands, saved to disk
    plot(x="k", metric="avg_update_ns", show_variance=True,
         grid=True, ncols=3, save_dir="results/")

    # ours6eps memory: max_saved_points vs k, one line per H value,
    # with a reference line showing how many points other algorithms would save
    from data_visualizer import plot_ours6eps_memory
    plot_ours6eps_memory(x="k", filters={"eps": 0.5, "d": 3})

    # same but sweep over n, grid layout, saved to disk
    plot_ours6eps_memory(x="n", grid=True, ncols=3, save_dir="results/")
"""

import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RESULTS_FOLDER = "/home/simpatine/Desktop/uni/Papers/k-center_Clustering/results/"
RESULTS_PATH   = RESULTS_FOLDER + "results.json"


# ---------------------------------------------------------------------------
# Results loading
# ---------------------------------------------------------------------------

def load_results(path=RESULTS_PATH, run_id=-1):
    """Load the most recent results payload from results.json.

    Accepts both the list-of-payloads format (takes the last entry) and
    the legacy bare-object format for backwards compatibility.
    """
    with open(path, "r") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data[run_id]["results"]
    return data["results"]


# ---------------------------------------------------------------------------
# Auto-scaling
# ---------------------------------------------------------------------------

# Maps metric-name suffixes to (multiplier, default_ylabel) pairs so that
# the caller doesn't have to think about unit conversion for common cases.
_AUTO_SCALES = {
    "_ns":  (1 / 1_000_000,   "ms"),
    "_kb":  (1 / 1_024,       "MB"),
}


def _auto_scale(metric):
    """Return (scale_factor, unit_label) inferred from the metric name."""
    for suffix, (factor, unit) in _AUTO_SCALES.items():
        if metric.endswith(suffix):
            return factor, unit
    return 1.0, ""


def _auto_ylabel(metric, unit):
    """Build a human-readable y-axis label from the metric name and unit."""
    ylabel = {
        "avg_update_ns"    : "Average update time",
        "total_update_ns"  : "Total update time",
        "mean_ratio"       : "Approximation ratio (mean vs baseline)",
        "max_ratio"        : "Approximation ratio (max vs baseline)",
    }
    if metric in ylabel.keys():
        pretty = ylabel[metric]
    else:
        pretty = metric.replace("_", " ").strip()
    if unit:
        return f"{pretty} ({unit})"
    return pretty


# Metrics emitted by the approximation-scoring path (scorer.aggregate_ratio).
# They are dimensionless per-query ratios against the baseline algorithm, so
# they get no unit scaling and a y=1 reference line ("as good as baseline").
_RATIO_METRICS = {"mean_ratio", "max_ratio"}


def _is_ratio_metric(metric):
    return metric in _RATIO_METRICS


# ---------------------------------------------------------------------------
# Known parameter names (the set of keys that appear in run["params"])
# ---------------------------------------------------------------------------

_KNOWN_PARAMS = {"n", "k", "d", "eps", "max_n_active", "H"}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ok_runs(run_list):
    """Filter to runs that completed successfully and have metrics."""
    return [r for r in run_list if r.get("status") == "ok" and r.get("metrics")]


def _mean_std(values):
    """Return (mean, std) for a list of floats; (nan, nan) if empty."""
    if not values:
        return float("nan"), float("nan")
    arr = np.array(values, dtype=float)
    return arr.mean(), arr.std(ddof=0)


# ---------------------------------------------------------------------------
# Unified data collection
# ---------------------------------------------------------------------------

def _collect(results, x, metric, scale, algos, filters, exclude_algos=None):
    """Gather metric values grouped by (group_key, algo, x_value).

    Returns
    -------
    grouped : dict
        grouped[group_key][algo][x_value] = [metric_values_across_seeds]
        where group_key is a tuple of (param_name, value) pairs for every
        param that is neither `x` nor in `filters`.

    Runs whose metric value is missing, None (a degenerate cell with no
    scorable queries), or non-finite (an infeasible / divide-by-zero ratio)
    are skipped, so ratio metrics plot cleanly without crashing on None.
    """
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for algo, param_runs in results.items():
        if algos is not None and algo not in algos:
            continue
        if exclude_algos and algo in exclude_algos:
            continue

        for run_list in param_runs.values():
            for run in _ok_runs(run_list):
                p = run["params"]

                # Skip runs that don't match the caller's filters.
                if filters:
                    if any(p.get(fk) != fv for fk, fv in filters.items()):
                        continue

                x_val = p.get(x)
                # For parameters like max_n_active that can be None, skip
                # runs where the x-axis value is missing.
                if x_val is None:
                    continue

                # The group key is everything in params except x and the
                # filtered keys (those are constant across the group).
                filter_keys = set(filters) if filters else set()
                group_parts = tuple(
                    (k, v) for k, v in sorted(p.items())
                    if k != x and k not in filter_keys
                    and k in _KNOWN_PARAMS and v is not None
                )

                m = run["metrics"]
                if metric not in m:
                    continue
                val = m[metric]
                if val is None:
                    continue
                try:
                    fval = float(val)
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(fval):
                    continue

                grouped[group_parts][algo][x_val].append(fval * scale)

    return grouped


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def _draw_lines(ax, algo_xvals, show_variance):
    """Plot one line per algorithm onto *ax*."""
    for algo, xdict in sorted(algo_xvals.items()):
        xs    = sorted(xdict)
        means = []
        stds  = []

        for xv in xs:
            m, s = _mean_std(xdict[xv])
            means.append(m)
            stds.append(s)

        means = np.array(means)
        stds  = np.array(stds)

        if show_variance:
            (line,) = ax.plot(xs, means, marker="o", label=algo)
            color   = line.get_color()
            ax.fill_between(xs, means - stds, means + stds,
                            alpha=0.18, color=color)
            ax.errorbar(xs, means, yerr=stds,
                        fmt="none", color=color, capsize=4, linewidth=1)
        else:
            ax.plot(xs, means, marker="o", label=algo)


def _group_title(group_key):
    """Turn a group key into a readable subplot title.

    group_key is a tuple of (param_name, value) pairs, e.g.
    (("d", 10), ("eps", 0.5), ("n", 1000)).
    """
    _PRETTY = {"n": "N", "k": "k", "d": "D", "eps": "ε", "max_n_active": "max_active"}
    parts = [f"{_PRETTY.get(k, k)}={v}" for k, v in group_key]
    return ", ".join(parts)


def _configure_axes(ax, algo_xvals, logx, logy):
    """Apply improved tick formatting to both axes.

    X-axis
    ------
    - One tick per actual data point so every plotted x value is labelled.
    - Labels are formatted as integers when all values are whole numbers,
      otherwise as compact floats.  They are rotated 45° to avoid overlap.

    Y-axis (log scale)
    ------------------
    - Major ticks at every power-of-ten decade.
    - Minor ticks at 2×, 3×, … 9× each decade (subs=range(2,10)) for dense
      coverage without cluttering the label space.
    - ScalarFormatter for majors so values read as plain numbers (e.g. 0.1,
      1, 10) rather than scientific notation (e.g. 1e-1, 1e0, 1e1).

    Y-axis (linear scale)
    ---------------------
    - AutoMinorLocator adds 4 minor ticks per major interval.
    """
    # --- collect all x values actually plotted ----------------------------
    all_xs = sorted({xv for xdict in algo_xvals.values() for xv in xdict})

    if all_xs:
        if logx:
            # In log mode, FixedLocator on the raw values works correctly.
            ax.set_xticks(all_xs)
        else:
            ax.set_xticks(all_xs)

        # Format: integer when all values are whole numbers, else compact float.
        if all(float(v).is_integer() for v in all_xs):
            labels = [str(int(v)) for v in all_xs]
        else:
            labels = [f"{v:g}" for v in all_xs]

        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

    # --- y-axis tick density ----------------------------------------------
    if logy:
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=15))
        # FuncFormatter writes plain numbers (e.g. 0.1, 1, 10, 100) and
        # never suppresses labels, unlike ScalarFormatter on log axes.
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(
            lambda val, _: f"{val:g}"
        ))
        ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=range(2, 10), numticks=100))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        # Ensure minor gridlines are drawn if the axes grid is on.
        ax.grid(True, which="minor", linestyle=":", alpha=0.25)
    else:
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(5))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot(
    x,
    metric        = "avg_update_ns",
    ylabel        = None,
    algos         = None,
    filters       = None,
    show_variance = False,
    grid          = False,
    ncols         = 3,
    subplot_size  = (6, 4),
    save_dir      = None,
    fmt           = "png",
    logx          = False,
    logy          = False,
    scale         = None,
    results_path  = RESULTS_PATH,
    run_id        = -1,
    show          = True,
    ref_line      = None,
    exclude_algos = None,
):
    """Unified plotting function for the dynamic k-center benchmark suite.

    Parameters
    ----------
    x : str
        Parameter to put on the x-axis.  Any key from run["params"]:
        "k", "n", "d", "eps", "max_n_active", etc.
    metric : str
        Key inside run["metrics"] to plot, e.g. "avg_update_ns",
        "total_update_ns", "peak_rss_kb", "avg_query_ns", etc.
    ylabel : str or None
        Y-axis label.  Auto-generated from the metric name if None.
    algos : list[str] or None
        Algorithms to include.  None means all.
    filters : dict or None
        Fixed parameter constraints, e.g. {"eps": 0.5, "d": 10}.
        Runs not matching are excluded.  Filtered params are omitted
        from subplot titles (they're constant across every subplot).
    show_variance : bool
        Draw ±1 std shaded band and error bars across seeds.
    grid : bool
        Pack all subplots into one figure instead of showing them
        individually.  The grid is saved as a single file.
    ncols : int
        Number of columns in the grid (ignored when grid=False).
    subplot_size : (float, float)
        (width, height) in inches for each subplot cell.
    save_dir : str or None
        Directory to write image files into.  None = don't save.
    fmt : str
        Image format passed to savefig ("png", "pdf", ...).
    logx : bool
        Use logarithmic x-axis.
    logy : bool
        Use logarithmic y-axis.
    scale : float or None
        Multiplier applied to every metric value before plotting.
        When None the scale is inferred from the metric name
        (e.g. *_ns → ns-to-ms, *_kb → KB-to-MB).  Pass 1.0 to
        disable auto-scaling.
    results_path : str
        Path to the results JSON file.
    """
    # --- resolve scale and ylabel -----------------------------------------
    if scale is None:
        scale, unit = _auto_scale(metric)
    else:
        unit = ""

    if ylabel is None:
        ylabel = _auto_ylabel(metric, unit)

    # --- load and collect -------------------------------------------------
    results = load_results(results_path, run_id)
    grouped = _collect(results, x, metric, scale, algos, filters,
                       exclude_algos=exclude_algos)

    group_keys = sorted(grouped)
    n_groups   = len(group_keys)

    if n_groups == 0:
        print("No data to plot.")
        return

    # --- prefix for saved filenames ---------------------------------------
    prefix = f"plot_{metric}_vs_{x}"

    # --- grid mode --------------------------------------------------------
    if grid:
        ncols  = min(ncols, n_groups)
        nrows  = (n_groups + ncols - 1) // ncols
        w, h   = subplot_size
        fig, axes = plt.subplots(
            nrows, ncols,
            figsize=(w * ncols, h * nrows),
            squeeze=False,
        )
        flat_axes = axes.flat

        for ax, gk in zip(flat_axes, group_keys):
            _draw_lines(ax, grouped[gk], show_variance)
            if ref_line is not None:
                ax.axhline(ref_line, color="0.4", linestyle="--", linewidth=1,
                           zorder=0, label=f"baseline ({ref_line:g})")
            ax.set_title(_group_title(gk), fontsize=9)
            ax.set_xlabel(x)
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=7)
            ax.grid(True, linestyle="--", alpha=0.4)
            if logx: ax.set_xscale("log")
            if logy: ax.set_yscale("log")
            _configure_axes(ax, grouped[gk], logx, logy)

        for ax in list(flat_axes)[n_groups:]:
            ax.set_visible(False)

        fig.tight_layout()

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"{prefix}_grid.{fmt}")
            fig.savefig(path, format=fmt)

        if show:
            plt.show()
        else:
            plt.close(fig)

    # --- individual mode --------------------------------------------------
    else:
        for gk in group_keys:
            fig, ax = plt.subplots(figsize=subplot_size)

            _draw_lines(ax, grouped[gk], show_variance)
            if ref_line is not None:
                ax.axhline(ref_line, color="0.4", linestyle="--", linewidth=1,
                           zorder=0, label=f"baseline ({ref_line:g})")
            ax.set_title(_group_title(gk))
            ax.set_xlabel(x)
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.4)
            if logx: ax.set_xscale("log")
            if logy: ax.set_yscale("log")
            _configure_axes(ax, grouped[gk], logx, logy)
            fig.tight_layout()

            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                parts = [f"{k}{v}" for k, v in gk]
                fname = f"{prefix}_{'_'.join(parts)}.{fmt}"
                fig.savefig(os.path.join(save_dir, fname), format=fmt)

            if not show:
                plt.close(fig)

        if show:
            plt.show()


# ---------------------------------------------------------------------------
# Approximation-ratio analysis
# ---------------------------------------------------------------------------

def plot_approx_ratio(
    x,
    metric        = "mean_ratio",
    baseline      = "gonzales",
    show_baseline = False,
    ylabel        = None,
    algos         = None,
    filters       = None,
    show_variance = False,
    grid          = False,
    ncols         = 3,
    subplot_size  = (6, 4),
    save_dir      = None,
    fmt           = "png",
    logx          = False,
    logy          = False,
    results_path  = RESULTS_PATH,
    run_id        = -1,
    show          = True,
):
    """Plot the per-query approximation ratio against the baseline.

    Thin wrapper over :func:`plot` for the metrics emitted by the
    approximation-scoring path (``mean_ratio`` / ``max_ratio``). It draws a
    dashed y=1 reference line ("as good as the baseline") and, by default,
    hides the baseline algorithm's own line, which is identically 1.0 and so
    coincides with that reference.

    Parameters
    ----------
    metric : str
        ``"mean_ratio"`` (default) or ``"max_ratio"``.
    baseline : str
        Name of the baseline algorithm (default ``"gonzales"``). Excluded
        from the plotted lines unless *show_baseline* is True.
    show_baseline : bool
        Draw the baseline algorithm's flat 1.0 line in addition to the
        reference line.
    Other parameters match :func:`plot`.
    """
    if metric not in _RATIO_METRICS:
        raise ValueError(
            "plot_approx_ratio expects metric in {}; got {!r}".format(
                sorted(_RATIO_METRICS), metric))

    exclude = None if show_baseline else ([baseline] if baseline else None)

    plot(
        x             = x,
        metric        = metric,
        ylabel        = ylabel,
        algos         = algos,
        filters       = filters,
        show_variance = show_variance,
        grid          = grid,
        ncols         = ncols,
        subplot_size  = subplot_size,
        save_dir      = save_dir,
        fmt           = fmt,
        logx          = logx,
        logy          = logy,
        scale         = 1.0,        # ratios are dimensionless; never auto-scale
        results_path  = results_path,
        run_id        = run_id,
        show          = show,
        ref_line      = 1.0,
        exclude_algos = exclude,
    )


# ---------------------------------------------------------------------------
# ours6eps memory analysis
# ---------------------------------------------------------------------------

def _n_guesses(eps, dmin=1e-5, dmax=1e5):
    """Mirror of shared_functions.h::generate_guesses: count the number of
    gamma values produced for a given eps.

    The C++ loop is:
        Gamma.push_back(dmin);
        while (Gamma.back() < dmax)
            Gamma.push_back(Gamma.back() * (1.0 + eps));
    So the count is floor(log_{1+eps}(dmax/dmin)) + 1 extra for the
    starting value, plus 1 more because the loop pushes one entry that
    equals or exceeds dmax before exiting.
    """
    import math
    if eps <= 0:
        raise ValueError("eps must be positive")
    # Reproduce the C++ loop exactly in Python.
    count = 1
    val = dmin
    while val < dmax:
        val *= (1.0 + eps)
        count += 1
    return count


def plot_ours6eps_memory(
    x,
    filters       = None,
    show_variance = False,
    grid          = False,
    ncols         = 3,
    subplot_size  = (6, 4),
    save_dir      = None,
    fmt           = "png",
    logx          = False,
    logy          = False,
    results_path  = RESULTS_PATH,
    run_id        = -1,
    show          = True,
    ylabel        = "max saved points",
):
    """Plot ours6eps max_saved_points vs *x*, one line per H value.

    Each line corresponds to a distinct value of the H parameter (the
    ordering-bound fed to the generator).  H=-1 is displayed as
    "H=∞ (unbounded)".

    A horizontal reference line is drawn for every subplot at
        max_n_active × n_guesses(eps)
    which is the maximum number of point-copies the other algorithms
    (ours2eps, sozio, bateni) would save for the same run parameters:
    they each keep one copy per active point, replicated across every
    gamma guess.  When max_n_active is None (no cap) the reference line
    is omitted and a warning is printed.

    Parameters
    ----------
    x : str
        Parameter to put on the x-axis, e.g. "k", "n", "max_n_active".
    filters : dict or None
        Fixed parameter constraints, e.g. {"eps": 0.5, "d": 10}.
    show_variance : bool
        Draw ±1 std shaded band and error bars across seeds.
    grid : bool
        Pack all subplots into one figure.
    ncols : int
        Columns in the grid (ignored when grid=False).
    subplot_size : (float, float)
        (width, height) in inches per subplot cell.
    save_dir : str or None
        Directory to write image files into.  None = don't save.
    fmt : str
        Image format passed to savefig ("png", "pdf", ...).
    logx / logy : bool
        Logarithmic axes.
    results_path : str
        Path to results.json.
    run_id : int
        Which payload to load from the results list (-1 = most recent).
    show : bool
        Call plt.show() at the end.
    ylabel : str
        Y-axis label.
    """
    results = load_results(results_path, run_id)

    # ------------------------------------------------------------------
    # Collect ours6eps runs only.
    # grouped[group_key][H_label][x_val] = [max_saved_points, ...]
    # ref_line[group_key]                = reference value (float or None)
    # ------------------------------------------------------------------
    grouped  = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    ref_line = {}   # group_key -> float or None

    filter_keys = set(filters) if filters else set()

    ours6eps_runs = results.get("ours6eps", {})
    for run_list in ours6eps_runs.values():
        for run in _ok_runs(run_list):
            p = run["params"]
            m = run["metrics"]

            if "max_saved_points" not in m:
                continue

            # Apply caller's filters.
            if filters and any(p.get(fk) != fv for fk, fv in filters.items()):
                continue

            x_val = p.get(x)
            if x_val is None:
                continue

            # H label: -1 means unbounded.
            H = p.get("H")
            if H is None:
                H_label = "ours6eps H=? (missing)"
            elif H == -1:
                H_label = "ours6eps H=∞ (unbounded)"
            else:
                H_label = f"ours6eps H={H}"

            # Group key: all known params except x, H, and filtered keys.
            group_parts = tuple(
                (k, v) for k, v in sorted(p.items())
                if k != x
                and k != "H"
                and k not in filter_keys
                and k in _KNOWN_PARAMS
                and v is not None
            )

            grouped[group_parts][H_label][x_val].append(m["max_saved_points"])

            # Reference line: max_n_active × n_guesses(eps).
            # Compute once per group; use the first run we encounter.
            if group_parts not in ref_line:
                mna = p.get("max_n_active")
                eps = p.get("eps")
                if mna is not None and eps is not None:
                    ref_line[group_parts] = mna * _n_guesses(eps)
                else:
                    ref_line[group_parts] = None

    group_keys = sorted(grouped)
    n_groups   = len(group_keys)

    if n_groups == 0:
        print("No ours6eps data to plot.")
        return

    prefix = f"ours6eps_memory_vs_{x}"

    # ------------------------------------------------------------------
    # Drawing helper: one subplot
    # ------------------------------------------------------------------
    def _draw_subplot(ax, gk):
        h_xvals = grouped[gk]

        # One line per H value, sorted so H=∞ is last.
        def _h_sort_key(label):
            if "∞" in label:
                return float("inf")
            try:
                return int(label.split("=")[1])
            except (IndexError, ValueError):
                return -1

        for h_label in sorted(h_xvals, key=_h_sort_key):
            xdict = h_xvals[h_label]
            xs    = sorted(xdict)
            means = []
            stds  = []
            for xv in xs:
                mv, sv = _mean_std(xdict[xv])
                means.append(mv)
                stds.append(sv)
            means = np.array(means)
            stds  = np.array(stds)

            if show_variance:
                (line,) = ax.plot(xs, means, marker="o", label=h_label)
                color   = line.get_color()
                ax.fill_between(xs, means - stds, means + stds,
                                alpha=0.18, color=color)
                ax.errorbar(xs, means, yerr=stds,
                            fmt="none", color=color, capsize=4, linewidth=1)
            else:
                ax.plot(xs, means, marker="o", label=h_label)

        # Reference line: other algorithms' memory usage.
        ref = ref_line.get(gk)
        if ref is not None:
            ax.axhline(
                ref,
                color="red",
                linestyle="--",
                linewidth=1.2,
                label=f"others (max_active × guesses = {int(ref)})",
            )
        else:
            print(f"[plot_ours6eps_memory] Warning: could not compute reference line "
                  f"for group {_group_title(gk)} (max_n_active or eps missing).")

    if ylabel is None:
        ylabel = "Max number of saved points"

    # ------------------------------------------------------------------
    # Grid vs. individual
    # ------------------------------------------------------------------
    if grid:
        ncols_ = min(ncols, n_groups)
        nrows  = (n_groups + ncols_ - 1) // ncols_
        w, h   = subplot_size
        fig, axes = plt.subplots(
            nrows, ncols_,
            figsize=(w * ncols_, h * nrows),
            squeeze=False,
        )
        flat_axes = axes.flat

        for ax, gk in zip(flat_axes, group_keys):
            _draw_subplot(ax, gk)
            ax.set_title(_group_title(gk), fontsize=9)
            ax.set_xlabel(x)
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=7)
            ax.grid(True, linestyle="--", alpha=0.4)
            if logx: ax.set_xscale("log")
            if logy: ax.set_yscale("log")
            _configure_axes(ax, {hl: xd for hl, xd in grouped[gk].items()}, logx, logy)

        for ax in list(flat_axes)[n_groups:]:
            ax.set_visible(False)

        fig.tight_layout()

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"{prefix}_grid.{fmt}")
            fig.savefig(path, format=fmt)

        if show:
            plt.show()
        else:
            plt.close(fig)

    else:
        for gk in group_keys:
            fig, ax = plt.subplots(figsize=subplot_size)

            _draw_subplot(ax, gk)
            ax.set_title(_group_title(gk))
            ax.set_xlabel(x)
            ax.set_ylabel(ylabel)
            ax.legend()
            ax.grid(True, linestyle="--", alpha=0.4)
            if logx: ax.set_xscale("log")
            if logy: ax.set_yscale("log")
            _configure_axes(ax, {hl: xd for hl, xd in grouped[gk].items()}, logx, logy)
            fig.tight_layout()

            if save_dir is not None:
                os.makedirs(save_dir, exist_ok=True)
                parts = [f"{k}{v}" for k, v in gk]
                fname = f"{prefix}_{'_'.join(parts)}.{fmt}"
                fig.savefig(os.path.join(save_dir, fname), format=fmt)

            if not show:
                plt.close(fig)

        if show:
            plt.show()


# ---------------------------------------------------------------------------
# Backwards-compatible convenience wrappers
# ---------------------------------------------------------------------------

def plot_over_k(metric="avg_update_ns", ylabel=None, **kwargs):
    """Plot metric vs k.  Thin wrapper around plot() for compatibility."""
    plot(x="k", metric=metric, ylabel=ylabel, **kwargs)


def plot_over_n(metric="total_update_ns", ylabel=None, **kwargs):
    """Plot metric vs n.  Thin wrapper around plot() for compatibility."""
    plot(x="n", metric=metric, ylabel=ylabel, **kwargs)


def plot_over_nmax(metric="total_update_ns", ylabel=None, **kwargs):
    """Plot metric vs max_n_active.  Thin wrapper around plot() for compatibility."""
    plot(x="max_n_active", metric=metric, ylabel=ylabel, **kwargs)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _parse_filter(s):
    """Parse a single 'key=value' string into (key, typed_value).

    Values are auto-cast: int if possible, then float, then kept as str.
    The literal 'none' (case-insensitive) maps to Python None.
    """
    if "=" not in s:
        raise ValueError(f"filter must be key=value, got: {s!r}")
    k, v = s.split("=", 1)
    if v.lower() == "none":
        return k, None
    for cast in (int, float):
        try:
            return k, cast(v)
        except ValueError:
            continue
    return k, v


def _run_from_config(config_path):
    """Load a JSON array of plot specs and run each one in batch mode.

    Each dict in the array maps to keyword arguments of the target
    function.  The optional ``"function"`` key selects which plotting
    function to call:

    * ``"plot"`` (default) -- the general :func:`plot` function.
    * ``"ours6eps_memory"`` -- :func:`plot_ours6eps_memory`.

    Missing keys get the default values from the target function's
    signature.  Every plot is saved (show=False); a ``"save_dir"`` must
    be present in each spec or a shared default is used.

    Example spec for ours6eps_memory::

        {
            "function": "ours6eps_memory",
            "x": "k",
            "filters": {"eps": 0.5, "d": 3},
            "grid": true,
            "save_dir": "results/"
        }
    """
    with open(config_path, "r") as f:
        specs = json.load(f)

    if not isinstance(specs, list):
        raise ValueError("config file must contain a JSON array of plot specs")

    # Shared aliases accepted by both functions.
    _ALIASES = {
        "show_variance": "show_variance",
        "variance":      "show_variance",
        "save":          "save_dir",
        "results":       "results_path",
        "filter":        "filters",
        "run_id":        "run_id",
    }

    # Parameters that belong only to plot() and must be dropped when calling
    # plot_ours6eps_memory() so we don't pass unexpected keyword arguments.
    _PLOT_ONLY_PARAMS = {"metric", "algos", "scale"}

    for i, spec in enumerate(specs):
        if "x" not in spec:
            raise ValueError(f"config entry {i} is missing the required 'x' key")

        # Pull out the function selector before normalising the rest.
        func_name = spec.get("function", "plot")

        # Normalise aliases so callers can use either name style.
        normalised = {}
        for k, v in spec.items():
            if k == "function":
                continue
            normalised[_ALIASES.get(k, k)] = v

        # subplot_size can come as a list from JSON; convert to tuple.
        if "subplot_size" in normalised:
            normalised["subplot_size"] = tuple(normalised["subplot_size"])

        # Force batch mode: save without showing.
        normalised["show"] = False
        if "save_dir" not in normalised or normalised["save_dir"] is None:
            # Fall back to the directory containing the config file.
            normalised["save_dir"] = os.path.dirname(os.path.abspath(config_path)) or "."

        if func_name in ("ours6eps_memory", "plot_ours6eps_memory"):
            # Drop keys that plot_ours6eps_memory doesn't accept.
            for p in _PLOT_ONLY_PARAMS:
                normalised.pop(p, None)
            plot_ours6eps_memory(**normalised)
            print(f"[{i+1}/{len(specs)}] saved ours6eps_memory plot for "
                  f"x={normalised['x']}")
        elif func_name in ("approx_ratio", "plot_approx_ratio"):
            # plot_approx_ratio accepts metric/algos but not scale.
            normalised.pop("scale", None)
            plot_approx_ratio(**normalised)
            print(f"[{i+1}/{len(specs)}] saved approx_ratio plot for "
                  f"x={normalised['x']}, "
                  f"metric={normalised.get('metric', 'mean_ratio')}")
        elif func_name in ("plot", None):
            plot(**normalised)
            print(f"[{i+1}/{len(specs)}] saved plot for x={normalised['x']}, "
                  f"metric={normalised.get('metric', 'avg_update_ns')}")
        else:
            raise ValueError(
                f"config entry {i}: unknown function {func_name!r}. "
                f"Valid values: 'plot', 'ours6eps_memory', 'approx_ratio'."
            )


def main():
    import sys
    from argparse import ArgumentParser

    # --- quick check: config-path mode vs normal CLI mode -----------------
    # If --config-path is the only real argument we take the batch path.
    # Otherwise we fall through to the full argparse CLI.

    if any(a.startswith("--config-path") for a in sys.argv[1:]):
        cp = ArgumentParser(description="Batch mode: run plots from a config file.")
        cp.add_argument("--config-path", type=str, required=True,
                        help="Path to a JSON array of plot specifications")
        args = cp.parse_args()
        _run_from_config(args.config_path)
        return

    parser = ArgumentParser(
        description="Plot benchmark results from the dynamic k-center suite.",
        epilog=(
            "Examples:\n"
            "  python3 data_visualizer.py -x n -m avg_update_ns --variance --grid\n"
            "  python3 data_visualizer.py -x k -m peak_rss_kb --logy --algos ours2eps sozio\n"
            "  python3 data_visualizer.py -x n -m total_update_ns -f eps=0.5 d=10 --save results/\n"
            "\n"
            "  # ours6eps memory plot (one line per H value + reference line):\n"
            "  python3 data_visualizer.py --function ours6eps_memory -x k -f eps=0.5 d=3\n"
            "  python3 data_visualizer.py --function ours6eps_memory -x n --grid --save results/\n"
            "\n"
            "Batch mode (mutually exclusive with the flags above):\n"
            "  python3 data_visualizer.py --config-path plots.json\n"
        ),
    )

    parser.add_argument("--function", default="plot",
                        choices=["plot", "ours6eps_memory", "approx_ratio"],
                        help=(
                            "Which plotting function to call. "
                            "'plot' (default): general metric plot for any algorithm. "
                            "'ours6eps_memory': max_saved_points vs x for ours6eps, "
                            "one line per H value plus a reference line for other algorithms. "
                            "'approx_ratio': approximation ratio vs the baseline "
                            "(use -m mean_ratio or max_ratio; draws a y=1 reference line). "
                            "When using 'ours6eps_memory', --metric/--algos/--scale are ignored."
                        ))
    parser.add_argument("-x", required=True,
                        help="Parameter for the x-axis (k, n, d, eps, max_n_active, ...)")
    parser.add_argument("-m", "--metric", default="avg_update_ns",
                        help="Metric key from run['metrics'] (default: avg_update_ns). "
                             "Ignored when --function ours6eps_memory.")
    parser.add_argument("--ylabel", default=None,
                        help="Y-axis label (auto-generated if omitted)")
    parser.add_argument("--algos", nargs="+", default=None,
                        help="Algorithms to include (default: all). "
                             "Ignored when --function ours6eps_memory.")
    parser.add_argument("-f", "--filter", nargs="+", default=None, metavar="KEY=VAL",
                        help="Restrict to runs matching these params, e.g. -f eps=0.5 d=10")
    parser.add_argument("--variance", action="store_true",
                        help="Draw ±1 std shaded band and error bars")
    parser.add_argument("--grid", action="store_true",
                        help="Pack all subplots into one figure")
    parser.add_argument("--ncols", type=int, default=3,
                        help="Columns in grid layout (default: 3)")
    parser.add_argument("--subplot-size", type=float, nargs=2, default=[6, 4],
                        metavar=("W", "H"),
                        help="Subplot width and height in inches (default: 6 4)")
    parser.add_argument("--save", default=None, metavar="DIR",
                        help="Directory to save figures into")
    parser.add_argument("--fmt", default="png",
                        help="Image format for saved figures (default: png)")
    parser.add_argument("--logx", action="store_true",
                        help="Logarithmic x-axis")
    parser.add_argument("--logy", action="store_true",
                        help="Logarithmic y-axis")
    parser.add_argument("--scale", type=float, default=None,
                        help="Multiplier for metric values (auto-detected if omitted). "
                             "Ignored when --function ours6eps_memory.")
    parser.add_argument("--results", default=RESULTS_PATH,
                        help=f"Path to results.json (default: {RESULTS_PATH})")
    parser.add_argument("--run-id", type=int, default=-1,
                        help="The run that the visualizer selects out of all in the results file")
    parser.add_argument("--baseline", default="gonzales",
                        help="Baseline algorithm for --function approx_ratio "
                             "(default: gonzales); its flat 1.0 line is hidden unless "
                             "--show-baseline is set.")
    parser.add_argument("--show-baseline", action="store_true",
                        help="With --function approx_ratio, also draw the baseline's "
                             "own (identically 1.0) line.")

    args = parser.parse_args()

    filters = None
    if args.filter:
        filters = dict(_parse_filter(f) for f in args.filter)

    # Shared keyword arguments accepted by both functions.
    shared_kwargs = dict(
        x             = args.x,
        filters       = filters,
        show_variance = args.variance,
        grid          = args.grid,
        ncols         = args.ncols,
        subplot_size  = tuple(args.subplot_size),
        save_dir      = args.save,
        fmt           = args.fmt,
        logx          = args.logx,
        logy          = args.logy,
        results_path  = args.results,
        run_id        = args.run_id,
        ylabel        = args.ylabel,
    )

    if args.function == "ours6eps_memory":
        plot_ours6eps_memory(**shared_kwargs)
    elif args.function == "approx_ratio":
        # Default the metric to mean_ratio unless the user asked for a ratio.
        metric = args.metric if args.metric in _RATIO_METRICS else "mean_ratio"
        plot_approx_ratio(
            **shared_kwargs,
            metric        = metric,
            algos         = args.algos,
            baseline      = args.baseline,
            show_baseline = args.show_baseline,
        )
    else:
        plot(
            **shared_kwargs,
            metric = args.metric,
            algos  = args.algos,
            scale  = args.scale,
        )


if __name__ == "__main__":
    main()