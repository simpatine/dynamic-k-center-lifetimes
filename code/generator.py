"""
generator.py -- streaming dataset generator for dynamic k-center experiments.

Pipeline:
  1. (Lazily) define the coordinate of every point as a pure function of its id,
     so coordinates are never stored: memory stays O(n_active).
  2. Simulate the operation schedule in-memory: which insertions, deletions,
     and queries happen and in what order. The schedule is the only thing we
     have to materialize because dtime announcements may need to be patched
     when --max-n-active triggers a force-eviction earlier than the originally
     scheduled deletion.
  3. Stream the schedule line-by-line to stdout (when --file_path is "-",
     the default) or to a file. No string buffer of the whole dataset is
     ever built.

Two coordinate MODES (the schedule machinery is identical for both):
  * uniform            -- i.i.d. uniform points in [0,1]^d  (the original behaviour).
  * bateni_adversarial -- a self-similar (scale-free) metric that makes Bateni's
                    algorithm pay the multiplicative log(n_active) factor.
                    Points are leaves of a balanced b-ary HST embedded on a
                    line with geometric gaps G^i (G > b); the active set then
                    occupies Theta(log n_active) distinct distance scales, each
                    a threshold-graph instance costing Theta(k) per update.
                    See REPORT_bateni_logn.md for the mechanism.

Format on the wire is unchanged: a leading "n d" header line, then one line
per operation:
    I <time> <id> [c1;c2;...;cd] <dtime>?   # last field present iff --with-lifetimes
    D <time> <id>
    Q <time>

O(n_active) MEMORY / LIFETIMES.  With --with-lifetimes each insertion announces
its deletion time, and --max-n-active bounds the simultaneously-active set, so
both the generator and a lifetime-aware (or simply active-set-bounded) algorithm
run in memory proportional to n_active rather than the full stream length:

    python3 generator.py --mode bateni_adversarial -n 200000 --max-n-active 4096 \
        --with-lifetimes --announce-deletions --seed 1 | ./bateni 30 0.5

Examples:
    # original uniform behaviour (unchanged default)
    python3 generator.py -n 1000 -d 2 --seed 7 --query-mode random \
        --query-density 0.1 --with-lifetimes --announce-deletions | ./sozio 5 0.1

    # adversarial log(n_active) stream, bounded active set, lifetimes on
    python3 generator.py --mode bateni_adversarial -n 200000 --max-n-active 4096 \
        --with-lifetimes --announce-deletions --seed 1 | ./bateni 30 0.5
"""

import sys
import queue
import math
import numpy as np
from argparse import ArgumentParser

from dataset_config import *

# --------------------------------------------------------------------------
# Coordinate generation (pure functions of the point id => O(n_active) memory)
# --------------------------------------------------------------------------

def generate_coords_uniform(pt_id, seed_offset, d):
    """i.i.d. uniform point in [0,1]^d, deterministic per id."""
    local_rng = np.random.Generator(np.random.PCG64(seed=pt_id + seed_offset))
    return local_rng.random(d)


# Diameter target for the adversarial embedding: kept just under the algorithm's
# DMAX (1e5) so the whole construction lives inside the fixed distance-guess grid.
_ADV_DMAX_TARGET = 3.0e4


def make_adversarial_params(target_active, b, G):
    """Pick the tree depth/scale so that the b-ary HST has ~target_active leaves
    and a diameter ~_ADV_DMAX_TARGET. Returned dict is passed to the coord fn."""
    target_active = max(int(target_active), b)
    L = max(1, round(math.log(target_active, b)))   # depth: b**L ~ target_active
    nleaves = b ** L
    diam_unscaled = (b - 1) * (G ** L - 1) / (G - 1)
    scale = _ADV_DMAX_TARGET / diam_unscaled if diam_unscaled > 0 else 1.0
    return {"b": b, "G": G, "L": L, "nleaves": nleaves, "scale": scale}


def generate_coords_bateni_adversarial(pt_id, params, d):
    """Self-similar HST leaf position, deterministic per id (no storage).

    Leaf index = pt_id mod nleaves; with nleaves ~ n_active the active id-window
    keeps every leaf occupied, so the threshold graph at scale ~G^j is a disjoint
    union of nleaves/b^j cliques of size b^j (an ultrametric ball)."""
    b = params["b"]; G = params["G"]; L = params["L"]
    leaf = pt_id % params["nleaves"]
    pos = 0.0
    gi = 1.0
    x = leaf
    for _ in range(L):
        digit = x % b
        x //= b
        pos += digit * gi
        gi *= G
    pos *= params["scale"]
    coords = np.zeros(max(d, 1))
    coords[0] = pos                       # embed on the first axis
    return coords


# --------------------------------------------------------------------------
# Schedule simulation  (identical for both coordinate modes)
# --------------------------------------------------------------------------

def simulate(n, lifetimes, deletions, query_mode, query_density, max_n_active, H):

    import heapq

    pending = []
    active = set()

    if max_n_active is not None:
        horizon = max(2 * max_n_active, 2)
    else:
        horizon = n

    if H is not None:
        q = queue.Queue()
        running_max = 0

    i = 0
    t = 0
    while i < n:
        # Retire expired points so the active set stays bounded. This must happen
        # whether or not we EMIT a D line: with --with-lifetimes the deletion time
        # was already announced on the insertion line, so the algorithm learns of
        # the expiry from the dtime field and the generator only needs to free the
        # slot internally. Gating retirement on `deletions` would let the active
        # set grow without bound and deadlock under --max-n-active.
        while pending and pending[0][0] <= t:
            del_time, d = heapq.heappop(pending)
            if d in active:
                if deletions:
                    yield ["D", t, d, None]
                active.discard(d)

        if max_n_active is not None and len(active) >= max_n_active:
            t += 1
            continue

        min_d_time = t + 1
        if H is not None and q.qsize() == H + 1:
            running_max = max(running_max, q.get() + 1)
            min_d_time = max(min_d_time, running_max)

        del_time = max(min_d_time, int(np.random.randint(t + 1, t + 1 + horizon)))
        if H is not None:
            q.put(del_time)

        dtime_val = del_time if lifetimes else None
        yield ["I", t, i, dtime_val]
        active.add(i)
        heapq.heappush(pending, (del_time, i))

        if query_mode == "every":
            yield ["Q", t, None, None]
        elif query_mode == "random" and np.random.random() < query_density:
            yield ["Q", t, None, None]

        i += 1
        t += 1


# --------------------------------------------------------------------------
# Streaming emission
# --------------------------------------------------------------------------

def emit(n, lifetimes, deletions, query_mode, query_density, max_n_active, H,
         d, seed, out, mode="uniform", adv_params=None):
    """Write the header and operation lines to *out* one at a time."""
    out.write("{} {}\n".format(n, d))
    seed_offset = seed if seed is not None else 0
    for ev in simulate(n=n,
                       lifetimes=lifetimes,
                       deletions=deletions,
                       query_mode=query_mode,
                       query_density=query_density,
                       max_n_active=max_n_active,
                       H=H):
        type_, time, pt_id, dtime = ev
        if type_ == "I":
            if mode == "bateni_adversarial":
                coords = generate_coords_bateni_adversarial(pt_id, adv_params, d)
            else:
                coords = generate_coords_uniform(pt_id, seed_offset, d)
            # repr() on a numpy.float64 under NumPy 2.x wraps the value as
            # "np.float64(...)", which the C++ parser cannot read. Cast to
            # a plain Python float first so we get a bare numeric literal
            # with full round-trip precision (Python's repr is 17 digits).
            coord_str = ";".join(repr(float(c)) for c in coords)
            if dtime is None:
                out.write("I {} {} [{}]\n".format(time, pt_id, coord_str))
            else:
                out.write("I {} {} [{}] {}\n".format(time, pt_id, coord_str, dtime))
        elif type_ == "D":
            out.write("D {} {}\n".format(time, pt_id))
        else:  # "Q"
            out.write("Q {}\n".format(time))


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def main():
    parser = ArgumentParser()
    parser.add_argument("--file_path", type=str, default="-",
                        help="Output path. '-' (default) writes to stdout, "
                             "which lets generator.py be piped directly into "
                             "an algorithm.")
    parser.add_argument("-n", type=int, default=10,
                        help="Total number of insertions in the stream")
    parser.add_argument("-d", type=int, default=2,
                        help="Dimensionality of points in the dataset")
    parser.add_argument("--mode", type=str, default="uniform",
                        choices=["uniform", "bateni_adversarial"],
                        help="Coordinate distribution. 'uniform' (default) is "
                             "i.i.d. in [0,1]^d. 'bateni_adversarial' is the "
                             "self-similar HST that exposes the log(n_active) "
                             "factor in Bateni's algorithm.")
    parser.add_argument("--branching", type=int, default=2,
                        help="[bateni_adversarial] branching factor b of the HST")
    parser.add_argument("--gap", type=float, default=4.0,
                        help="[bateni_adversarial] geometric gap ratio G (>b)")
    parser.add_argument("--with-lifetimes", action="store_true",
                        help="Announce each point's deletion time on its "
                             "insertion line")
    parser.add_argument("--announce-deletions", action="store_true",
                        help="Emit explicit D operations at deletion time")
    parser.add_argument("--query-mode", type=str, default="none",
                        choices=["none", "every", "random"],
                        help="When to inject Q operations")
    parser.add_argument("--query-density", type=float, default=0.1,
                        help="Probability of a query after an update when "
                             "--query-mode=random")
    parser.add_argument("--max-n-active", type=int, default=None,
                        help="Upper bound on simultaneously-active points "
                             "(enables O(n_active) memory).")
    parser.add_argument("-H", type=int, default=None,
                        help="Measure of the tameness of input sequence")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed for reproducibility")
    
    parser.add_argument("--real-world-data", type=str, default="none",
                        choices=["none"] + list(REAL_WORLD_DATASETS.keys()),
                        help="Parse real world data from preselected databases. "
                             "Default paths for each dataset are defined in dataset_config.py.")
    parser.add_argument("--input-file", type=str, default=None,
                        help="Path to the raw input file for --real-world-data "
                             "(overrides the default in dataset_config.py)")
    parser.add_argument("--force-rerun", action="store_true",
                        help="Re-parse the database even if the transformed file already exists")
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()

    if args.real_world_data != "none":

        match args.real_world_data:
            case "gowalla":

                kwargs = dict(
                    force_rerun  = args.force_rerun,
                    verbose      = args.verbose,
                    query_mode   = args.query_mode,
                    query_density = args.query_density
                )
                # --file_path overrides the transformed-file default from dataset_config
                if args.file_path != "-":
                    kwargs["TRANSFORMED_FILE_PATH"] = args.file_path
                # --input-file overrides the raw-input default from dataset_config
                if args.input_file is not None:
                    kwargs["ORIGINAL_FILE_PATH"] = args.input_file

                gowalla_parser(**kwargs)
        
        return

    if args.seed is not None:
        np.random.seed(args.seed)
    if not args.with_lifetimes:
        # Without lifetimes the algorithms can only learn about a deletion
        # through an explicit D event, so announce_deletions is forced True.
        args.announce_deletions = True

    # Build the adversarial embedding parameters once. The tree is sized to the
    # active-set bound (the relevant n_active) when given, else to n.
    adv_params = None
    if args.mode == "bateni_adversarial":
        if args.gap <= args.branching:
            parser.error("--gap (G) must be > --branching (b) for clean separation")
        target_active = args.max_n_active if args.max_n_active is not None else args.n
        adv_params = make_adversarial_params(target_active, args.branching, args.gap)
        sys.stderr.write(
            "[generator:bateni_adversarial] b={b} G={G} depth(L)={L} nleaves={nleaves} "
            "scale={scale:.6g}  (active points span ~L distance scales)\n".format(**adv_params))

    kwargs = dict(n=args.n,
                  lifetimes=args.with_lifetimes,
                  deletions=args.announce_deletions,
                  query_mode=args.query_mode,
                  query_density=args.query_density,
                  max_n_active=args.max_n_active,
                  H=args.H,
                  d=args.d,
                  seed=args.seed,
                  mode=args.mode,
                  adv_params=adv_params)

    if args.file_path == "-":
        try:
            emit(out=sys.stdout, **kwargs)
            sys.stdout.flush()
        except BrokenPipeError:
            try:
                sys.stdout.close()
            except Exception:
                pass
            sys.exit(0)
    else:
        with open(args.file_path, "w", buffering=1) as f:
            emit(out=f, **kwargs)


if __name__ == "__main__":
    main()