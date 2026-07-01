"""
scorer.py -- solution-quality scoring for the dynamic k-center arena.

The arena's default (performance) path discards each algorithm's stdout; this
module is used only in the opt-in ``measure: approximation`` path. Given the
operation stream (to rebuild the active set at every query) and the algorithm's
per-query center lines (its stdout), it computes the achieved k-center radius at
each query:

    radius(q) = max_{p in active(q)} min_{c in centers(q)} dist(p, c)

The ratio against a baseline (Gonzalez) is then formed PER QUERY and only then
aggregated, because mean_q(a_q / g_q) != mean_q(a_q) / mean_q(g_q). The baseline
per-query radius vector is produced by scoring the baseline's own run and cached
by the arena; aggregate_ratio() consumes the two aligned vectors.

Alignment rule: exactly one stdout line is emitted per Q operation, in order
(no blank-skipping -- bateni emits one possibly-empty line per query, which we
treat as "infeasible at that query"). f.read().splitlines() preserves interior
empty lines and drops only the final terminator, so len(lines) == number of Q.
"""

import math


# --------------------------------------------------------------------------
# Wire-format parsing
# --------------------------------------------------------------------------

def _parse_insert(line):
    """Parse 'I <time> <id> [c1;c2;...] <dtime>?' -> (id, coords)."""
    lb = line.index("[")
    rb = line.index("]", lb)
    coord_field = line[lb + 1:rb].replace(" ", "")
    coords = [float(x) for x in coord_field.split(";") if x]
    pid = int(line[:lb].split()[2])
    return pid, coords


def _parse_id(line):
    """Second field of 'D <time> <id>' -> id."""
    return int(line.split()[2])


def _parse_centers(line):
    """Whitespace-separated center ids; empty line -> [] (infeasible)."""
    s = line.strip()
    if not s:
        return []
    return [int(tok) for tok in s.split()]


def _dist(a, b):
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


# --------------------------------------------------------------------------
# Per-query radii
# --------------------------------------------------------------------------

def radii_for_stream(ops_lines, center_lines, max_operations=None):
    """Replay *ops_lines* and score *center_lines* (one per Q, in order).

    *ops_lines* is an iterable of raw lines INCLUDING the 'n d' header as the
    first element. *center_lines* is the algorithm's stdout split via
    splitlines(). *max_operations*, when set, replays only the first N
    operation lines (mirrors the arena's head -n N+1 for real-world cells).

    Returns a dict:
        radii          list[float]   per-query radius (inf for an empty/
                                      infeasible center line)
        n_queries      int           number of Q ops replayed
        mismatch       str | None    set iff #center_lines != #Q ops
    """
    active = {}            # id -> coords
    radii = []
    centers_idx = 0
    n_center_lines = len(center_lines)
    mismatch = None

    it = iter(ops_lines)
    try:
        next(it)           # discard 'n d' header
    except StopIteration:
        return {"radii": [], "n_queries": 0, "mismatch": "empty stream"}

    seen_ops = 0
    for raw in it:
        line = raw.rstrip("\n")
        if not line:
            continue
        if max_operations is not None and seen_ops >= max_operations:
            break
        seen_ops += 1

        tag = line[0]
        if tag == "I":
            pid, coords = _parse_insert(line)
            active[pid] = coords
        elif tag == "D":
            active.pop(_parse_id(line), None)
        elif tag == "Q":
            if centers_idx >= n_center_lines:
                mismatch = "fewer center lines ({}) than Q ops".format(
                    n_center_lines)
                break
            centers = _parse_centers(center_lines[centers_idx])
            centers_idx += 1
            radii.append(_radius(active, centers))

    if mismatch is None and centers_idx != n_center_lines:
        mismatch = "more center lines ({}) than Q ops ({})".format(
            n_center_lines, centers_idx)

    return {"radii": radii, "n_queries": centers_idx, "mismatch": mismatch}


def _radius(active, centers):
    """max over active points of distance to the nearest center."""
    if not active:
        return 0.0
    if not centers:
        return math.inf
    # Dedup center ids (Gonzalez pads with repeats) and resolve to coords.
    cc = [active[c] for c in set(centers) if c in active]
    if not cc:
        return math.inf
    worst = 0.0
    for p in active.values():
        best = math.inf
        for c in cc:
            dd = _dist(p, c)
            if dd < best:
                best = dd
                if best == 0.0:
                    break
        if best > worst:
            worst = best
    return worst


# --------------------------------------------------------------------------
# Per-query ratio aggregation
# --------------------------------------------------------------------------

def aggregate_ratio(algo_radii, base_radii, eps_floor=1e-9):
    """Form per-query ratios algo/base and aggregate.

    A query is *scored* when the baseline radius is > eps_floor (ratio =
    a/g) or when both radii are ~0 (ratio = 1, the algorithm matches a
    zero-radius optimum). Two degenerate cases are excluded from the
    mean/max and surfaced as counts instead so the emitted numbers stay
    finite and plottable:
        - n_infeasible: algorithm returned no/empty solution (a = inf)
        - n_worse_than_zero: baseline achieved radius ~0 but algorithm did
          not (a > 0, g ~ 0) -- a genuine quality failure
    """
    n = len(algo_radii)
    if len(base_radii) != n:
        return {"error": "radii length mismatch: algo={} base={}".format(
            n, len(base_radii))}

    ratios = []
    n_infeasible = 0
    n_worse_than_zero = 0
    n_both_zero = 0
    for a, g in zip(algo_radii, base_radii):
        if math.isinf(a):
            n_infeasible += 1
            continue
        if g <= eps_floor:
            if a <= eps_floor:
                ratios.append(1.0)
                n_both_zero += 1
            else:
                n_worse_than_zero += 1
        else:
            ratios.append(a / g)

    if ratios:
        mean_ratio = sum(ratios) / len(ratios)
        max_ratio = max(ratios)
    else:
        mean_ratio = None
        max_ratio = None

    return {
        "mean_ratio": mean_ratio,
        "max_ratio": max_ratio,
        "n_queries": n,
        "n_scored": len(ratios),
        "n_both_zero": n_both_zero,
        "n_infeasible": n_infeasible,
        "n_worse_than_zero": n_worse_than_zero,
    }


# --------------------------------------------------------------------------
# Tiny CLI for standalone testing:  scorer.py ops.txt centers.txt [base.txt]
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import json

    ops_path = sys.argv[1]
    cent_path = sys.argv[2]
    with open(ops_path) as f:
        ops = f.read().splitlines()
    with open(cent_path) as f:
        cents = f.read().splitlines()

    scored = radii_for_stream(ops, cents)
    out = {"n_queries": scored["n_queries"], "mismatch": scored["mismatch"]}
    if len(sys.argv) > 3:
        with open(sys.argv[3]) as f:
            base_cents = f.read().splitlines()
        base = radii_for_stream(ops, base_cents)
        out["ratio"] = aggregate_ratio(scored["radii"], base["radii"])
    else:
        rr = [r for r in scored["radii"] if not math.isinf(r)]
        out["mean_radius"] = (sum(rr) / len(rr)) if rr else None
        out["max_radius"] = max(rr) if rr else None
    print(json.dumps(out, indent=2))