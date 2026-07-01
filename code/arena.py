"""
arena.py -- driver for the dynamic k-center benchmark suite.

Responsibilities:
  * Compile every algorithm listed in the sweep config to ``build/``.
  * Enumerate every (algorithm, n, k, d, eps, max_n_active, seed) cell.
  * Run each cell in its own subprocess pair:

        python3 generator.py ... --file_path -  |  ./build/<algo> <k> <eps>

    Generator stdout is piped directly into the algorithm's stdin so we
    never materialize the dataset on disk and the algorithm streams the
    operations in.
  * Cap address space per subprocess at ``total_memory_gb / n_cores`` so a
    runaway algorithm dies with bad_alloc instead of taking the whole
    machine down with the OOM killer. The cell is recorded as ``crashed``
    and the sweep continues.
  * Run up to ``--n_cores`` cells in parallel via ProcessPoolExecutor.
  * Collect per-cell metrics (peak_rss_kb and timing aggregates emitted by
    the C++ Benchmarking struct as a single JSON line on stderr) and write
    them to ``results/results.json`` in the same shape data_visualizer.py
    has always consumed.

Usage:
    python3 arena.py
    python3 arena.py --n_cores 4
    python3 arena.py --n_cores 8 --total_memory_gb 32
"""

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from dataset_config import REAL_WORLD_DATASETS

import scorer


PROJECT_DIR = "/home/simpatine/Desktop/uni/Papers/k-center_Clustering/"

DEFAULT_CONFIG = "code/sweep_config.json"
BUILD_DIR = "build"
RESULTS_DIR = "results"
RESULTS_FILE = "results.json"
GENERATOR_SCRIPT = "generator.py"

# Coordinate distributions accepted from a sweep's options.mode. Mirrors the
# --mode choices in generator.py; validated up front so a typo fails the whole
# sweep immediately instead of crashing every cell as generator_failed.
VALID_MODES = ("uniform", "bateni_adversarial")

# Distance metrics accepted from a sweep's options.metric. Passed to the
# algorithm subprocess via the KCENTER_METRIC environment variable, which
# shared_functions.h reads once at startup. "euclidean" is the default and
# leaves child env untouched; "spherical" selects the great-circle metric
# (points interpreted as [latitude, longitude] in degrees, distance in km).
VALID_METRICS = ("euclidean", "spherical")
DEFAULT_METRIC = "euclidean"

# Sweep entries default to performance benchmarking. measure="approximation"
# opts a sweep into solution-quality scoring against a baseline algorithm
# (Gonzalez): the algorithm's stdout is captured and scored per query, and the
# per-query ratio against the baseline is aggregated into the metrics dict.
VALID_MEASURES = ("performance", "approximation")
BASELINE_CACHE_DIRNAME = "_baseline_cache"

# Hard upper bound for a single cell (seconds). Generous because some sweeps
# are intentionally large; the memory cap will kill runaway processes long
# before this triggers.
DEFAULT_TIMEOUT_SECONDS = 60 * 10


# --------------------------------------------------------------------------
# Progress tracking utilities
# --------------------------------------------------------------------------

def format_duration(seconds):
    """Convert seconds to a human-readable duration string."""
    if seconds < 0:
        return "N/A"
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


# --------------------------------------------------------------------------
# Resource-limit plumbing
# --------------------------------------------------------------------------

def _make_preexec(bytes_limit):
    """Return a preexec_fn that caps RLIMIT_AS on the child, or None.

    Defined as a module-level factory so the returned closure is created
    fresh in the worker process and never has to cross a pickle boundary.
    """
    if not bytes_limit or bytes_limit <= 0:
        return None

    def _set():
        try:
            resource.setrlimit(resource.RLIMIT_AS, (bytes_limit, bytes_limit))
        except (ValueError, OSError):
            # Some platforms reject very small or very large caps; in that
            # case we just run without a cap rather than failing the cell.
            pass

    return _set


# --------------------------------------------------------------------------
# stderr metrics
# --------------------------------------------------------------------------

def parse_instrumentation(stderr_str):
    """Extract the JSON line emitted by Benchmarking::report from stderr.

    The C++ code prints exactly one JSON object on its own line. We scan
    from the end of the captured stderr backward so trailing log spam from
    a crashing run doesn't hide the metrics line emitted just before the
    crash. Returns the parsed dict or None if no JSON line is found.
    """
    if not stderr_str:
        return None
    for line in reversed(stderr_str.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


# --------------------------------------------------------------------------
# Subprocess execution
# --------------------------------------------------------------------------

def _algo_env(metric):
    """Return the environment for an algorithm subprocess.

    Inherits the parent environment and sets KCENTER_METRIC so
    shared_functions.h selects the requested distance metric. For the
    default ("euclidean", or anything falsy) the variable is left unset so
    the child environment is byte-identical to the pre-metric behaviour.
    """
    if not metric or metric == DEFAULT_METRIC:
        return None  # inherit parent env unchanged
    env = dict(os.environ)
    env["KCENTER_METRIC"] = metric
    return env


def run_one(executable, generator_path, gen_args, k, eps, timeout, mem_limit,
            metric=DEFAULT_METRIC):
    """Run one (generator | algorithm) pipeline and collect results."""
    preexec = _make_preexec(mem_limit)
    algo_env = _algo_env(metric)
    start = time.monotonic()

    try:
        gen = subprocess.Popen(
            [sys.executable, generator_path] + gen_args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=preexec,
        )
    except OSError as e:
        return {
            "status": "spawn_error",
            "wall_seconds": 0.0,
            "exit_code": None,
            "metrics": None,
            "stderr": "generator spawn failed: {}".format(e),
        }

    try:
        algo = subprocess.Popen(
            [executable, str(k), str(eps)],
            stdin=gen.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            preexec_fn=preexec,
            env=algo_env,
        )
    except OSError as e:
        gen.kill()
        try:
            gen.communicate(timeout=5)
        except Exception:
            pass
        return {
            "status": "spawn_error",
            "wall_seconds": 0.0,
            "exit_code": None,
            "metrics": None,
            "stderr": "algorithm spawn failed: {}".format(e),
        }

    # The parent must close its copy of gen.stdout so that when the
    # algorithm dies the generator's pipe truly breaks and it can exit
    # via SIGPIPE / BrokenPipeError instead of hanging on a write.
    gen.stdout.close()

    timed_out = False
    algo_stderr = b""
    try:
        _, algo_stderr = algo.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        algo.kill()
        gen.kill()
        try:
            _, algo_stderr = algo.communicate(timeout=10)
        except Exception:
            algo_stderr = b""

    # Drain the generator. Its stderr is small in normal operation; on
    # crash or memory-cap death we still want whatever message it left.
    gen_stderr = b""
    try:
        _, gen_stderr = gen.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        gen.kill()
        try:
            _, gen_stderr = gen.communicate(timeout=5)
        except Exception:
            gen_stderr = b""

    wall = time.monotonic() - start
    algo_rc = algo.returncode
    gen_rc = gen.returncode
    algo_err = algo_stderr.decode("utf-8", errors="replace") if algo_stderr else ""
    gen_err = gen_stderr.decode("utf-8", errors="replace") if gen_stderr else ""

    metrics = parse_instrumentation(algo_err)

    # If the generator died, the algorithm read EOF immediately and is
    # reporting zero ops processed. That isn't a real "ok" result. Treat
    # it like an algorithm crash so the cell is flagged and stderr is
    # preserved for debugging. SIGPIPE (-13) on the generator is benign
    # though: it just means the algorithm finished consuming input and
    # exited before draining the last bytes, which is normal.
    gen_failed = (gen_rc is not None and gen_rc != 0 and gen_rc != -13)

    if timed_out:
        status = "timeout"
    elif algo_rc != 0:
        status = "crashed"
    elif gen_failed:
        status = "generator_failed"
    elif metrics is None:
        status = "no_metrics"
    else:
        status = "ok"

    # Persist stderr only when the cell failed. A successful algorithm's
    # stderr is just the Benchmarking JSON line we already extracted into
    # metrics, so saving it again would bloat results.json with noise.
    if status == "ok":
        combined_stderr = ""
    else:
        combined_stderr = algo_err
        if gen_err.strip():
            combined_stderr += "\n--- generator stderr (exit {}) ---\n{}".format(
                gen_rc, gen_err
            )

    return {
        "status": status,
        "wall_seconds": wall,
        "exit_code": algo_rc,
        "generator_exit_code": gen_rc,
        "metrics": metrics,
        "stderr": combined_stderr,
    }


# --------------------------------------------------------------------------
# Scored execution (measure == "approximation")
# --------------------------------------------------------------------------
#
# These mirror run_one / run_one_realworld but (a) capture the algorithm's
# stdout (the per-query center lines) to a temp file instead of discarding it,
# and (b) make the operation stream available to the scorer. For synthetic
# cells a `tee` is interposed so the generated stream is logged while still
# feeding the algorithm; this materializes the stream on disk, which the
# performance path deliberately avoids, but scoring is opt-in and usually run
# at smaller n. For real-world cells the transformed file already on disk *is*
# the ops log, so no tee is needed. The metric flows through unchanged so
# spherical scoring uses the same distance as the run.

def run_one_scored(executable, generator_path, gen_args, k, eps, timeout,
                   mem_limit, metric=DEFAULT_METRIC):
    """generator | tee <ops_log> | algorithm, capturing stdout to a file.

    Returns the usual run dict plus ``ops_log`` and ``centers_file`` temp
    paths for the caller to score and then unlink.
    """
    preexec = _make_preexec(mem_limit)
    algo_env = _algo_env(metric)
    start = time.monotonic()
    ops_fd, ops_log = tempfile.mkstemp(prefix="arena_ops_", suffix=".txt")
    os.close(ops_fd)
    cent_fd, centers_file = tempfile.mkstemp(prefix="arena_cent_", suffix=".txt")

    def _fail(msg):
        for p in (ops_log, centers_file):
            try:
                os.unlink(p)
            except OSError:
                pass
        return {
            "status": "spawn_error", "wall_seconds": 0.0, "exit_code": None,
            "generator_exit_code": None, "metrics": None, "stderr": msg,
            "ops_log": None, "centers_file": None,
        }

    try:
        gen = subprocess.Popen(
            [sys.executable, generator_path] + gen_args,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, preexec_fn=preexec,
        )
    except OSError as e:
        os.close(cent_fd)
        return _fail("generator spawn failed: {}".format(e))

    try:
        tee = subprocess.Popen(
            ["tee", ops_log], stdin=gen.stdout, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, preexec_fn=preexec,
        )
    except OSError as e:
        gen.kill()
        try:
            gen.communicate(timeout=5)
        except Exception:
            pass
        os.close(cent_fd)
        return _fail("tee spawn failed: {}".format(e))
    gen.stdout.close()

    try:
        algo = subprocess.Popen(
            [executable, str(k), str(eps)], stdin=tee.stdout,
            stdout=cent_fd, stderr=subprocess.PIPE, preexec_fn=preexec,
            env=algo_env,
        )
    except OSError as e:
        tee.kill(); gen.kill()
        for p in (tee, gen):
            try:
                p.communicate(timeout=5)
            except Exception:
                pass
        os.close(cent_fd)
        return _fail("algorithm spawn failed: {}".format(e))
    os.close(cent_fd)
    tee.stdout.close()

    timed_out = False
    algo_stderr = b""
    try:
        _, algo_stderr = algo.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        algo.kill(); tee.kill(); gen.kill()
        try:
            _, algo_stderr = algo.communicate(timeout=10)
        except Exception:
            algo_stderr = b""

    for proc in (tee, gen):
        try:
            proc.communicate(timeout=10)
        except Exception:
            try:
                proc.kill()
                proc.communicate(timeout=5)
            except Exception:
                pass

    wall = time.monotonic() - start
    algo_rc = algo.returncode
    gen_rc = gen.returncode
    algo_err = algo_stderr.decode("utf-8", errors="replace") if algo_stderr else ""
    metrics = parse_instrumentation(algo_err)
    gen_failed = (gen_rc is not None and gen_rc != 0 and gen_rc != -13)

    if timed_out:
        status = "timeout"
    elif algo_rc != 0:
        status = "crashed"
    elif gen_failed:
        status = "generator_failed"
    elif metrics is None:
        status = "no_metrics"
    else:
        status = "ok"

    return {
        "status": status, "wall_seconds": wall, "exit_code": algo_rc,
        "generator_exit_code": gen_rc, "metrics": metrics,
        "stderr": "" if status == "ok" else algo_err,
        "ops_log": ops_log, "centers_file": centers_file,
    }


def run_one_realworld_scored(executable, transformed_file, k, eps, timeout,
                             mem_limit, max_operations=None,
                             metric=DEFAULT_METRIC):
    """Real-world scored cell: cat [| head] | algorithm, stdout -> temp file.

    The transformed file itself is the ops log (replayed with max_operations),
    so only the centers file is a temp artifact here.
    """
    cent_fd, centers_file = tempfile.mkstemp(prefix="arena_cent_", suffix=".txt")
    res = run_one_realworld(
        executable=executable, transformed_file=transformed_file, k=k, eps=eps,
        timeout=timeout, mem_limit=mem_limit, max_operations=max_operations,
        metric=metric, _stdout_fd=cent_fd,
    )
    res["ops_log"] = transformed_file       # already on disk; do NOT unlink
    res["centers_file"] = centers_file
    return res


# --------------------------------------------------------------------------
# Scoring glue: turn captured stdout + ops into ratio metrics
# --------------------------------------------------------------------------

def _cell_cache_path(cache_dir, cell_key):
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", cell_key)
    return os.path.join(cache_dir, safe + ".json")


def _read_lines(path):
    with open(path) as f:
        return f.read().splitlines()


def apply_scoring(task, run_result):
    """Score a finished scored run and fold the result into run_result.

    For a baseline cell: write the per-query radius vector to the cell cache
    and record a trivial 1.0 self-ratio. For a non-baseline cell: load the
    cached baseline vector and aggregate the per-query ratio into metrics.
    Temp artifacts are unlinked here (the real-world ops_log is never removed).
    """
    score = task["score"]
    ops_log = run_result.pop("ops_log", None)
    centers_file = run_result.pop("centers_file", None)
    is_rw = task.get("task_type") == "realworld"

    def _cleanup():
        for p in (ops_log, centers_file):
            if not p:
                continue
            if is_rw and p == ops_log:      # transformed file is shared; keep it
                continue
            try:
                os.unlink(p)
            except OSError:
                pass

    if run_result["status"] != "ok" or ops_log is None or centers_file is None:
        _cleanup()
        return

    try:
        ops = _read_lines(ops_log)
        cents = _read_lines(centers_file)
    except OSError as e:
        run_result["status"] = "score_error"
        run_result["stderr"] = (run_result.get("stderr") or "") + \
            "\nscore read failed: {}".format(e)
        _cleanup()
        return

    scored = scorer.radii_for_stream(
        ops, cents, max_operations=score.get("max_operations"))
    if scored["mismatch"]:
        run_result["status"] = "score_mismatch"
        run_result["stderr"] = (run_result.get("stderr") or "") + \
            "\nscore mismatch: {}".format(scored["mismatch"])
        _cleanup()
        return

    cache_path = _cell_cache_path(score["cache_dir"], score["cell_key"])
    metrics = run_result.get("metrics") or {}

    if score["is_baseline"]:
        os.makedirs(score["cache_dir"], exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump({"radii": scored["radii"],
                       "n_queries": scored["n_queries"]}, f)
        agg = scorer.aggregate_ratio(scored["radii"], scored["radii"])
    else:
        if not os.path.exists(cache_path):
            run_result["status"] = "baseline_missing"
            run_result["stderr"] = (run_result.get("stderr") or "") + \
                "\nbaseline cache absent for cell {}".format(score["cell_key"])
            _cleanup()
            return
        with open(cache_path) as f:
            base = json.load(f)
        agg = scorer.aggregate_ratio(scored["radii"], base["radii"])

    if "error" in agg:
        run_result["status"] = "score_mismatch"
        run_result["stderr"] = (run_result.get("stderr") or "") + \
            "\n" + agg["error"]
        _cleanup()
        return

    metrics.update(agg)
    run_result["metrics"] = metrics
    _cleanup()


# --------------------------------------------------------------------------
# Worker entry point (module-level so ProcessPoolExecutor can pickle it)
# --------------------------------------------------------------------------

def run_task(task):
    scored = task.get("score") is not None
    if task.get("task_type") == "realworld":
        if scored:
            run_result = run_one_realworld_scored(
                executable=task["executable"],
                transformed_file=task["transformed_file"],
                k=task["k"], eps=task["eps"], timeout=task["timeout"],
                mem_limit=task["mem_limit"],
                max_operations=task.get("max_operations"),
                metric=task.get("metric", DEFAULT_METRIC),
            )
            apply_scoring(task, run_result)
            run_result["seed"] = task["seed"]
            run_result["params"] = task["params"]
            return task, run_result
        return run_task_realworld(task)

    if scored:
        result = run_one_scored(
            executable=task["executable"],
            generator_path=task["generator_path"],
            gen_args=task["gen_args"],
            k=task["k"], eps=task["eps"], timeout=task["timeout"],
            mem_limit=task["mem_limit"],
            metric=task.get("metric", DEFAULT_METRIC),
        )
        apply_scoring(task, result)
        result["seed"] = task["seed"]
        result["params"] = task["params"]
        return task, result

    result = run_one(
        executable=task["executable"],
        generator_path=task["generator_path"],
        gen_args=task["gen_args"],
        k=task["k"],
        eps=task["eps"],
        timeout=task["timeout"],
        mem_limit=task["mem_limit"],
        metric=task.get("metric", DEFAULT_METRIC),
    )
    result["seed"] = task["seed"]
    result["params"] = task["params"]
    return task, result


# --------------------------------------------------------------------------
# Real-world dataset subprocess execution
# --------------------------------------------------------------------------

def run_one_realworld(executable, transformed_file, k, eps, timeout, mem_limit,
                      max_operations=None, metric=DEFAULT_METRIC,
                      _stdout_fd=None):
    """Run one (cat <file> [| head -n N+1] | algorithm) pipeline for a real-world cell.

    Mirrors run_one() but replaces the generator subprocess with ``cat``
    (and optionally ``head``) streaming the pre-built wire-format file.

    *max_operations* limits the number of I/D/Q lines fed to the algorithm.
    The header line is always passed through, so head is called with
    max_operations + 1 to exclude it from the count. When None the full
    file is streamed. SIGPIPE (-13) on cat or head is treated as benign.

    *metric* selects the algorithm's distance metric via KCENTER_METRIC;
    real-world Gowalla cells will typically pass "spherical".
    """
    preexec = _make_preexec(mem_limit)
    algo_env = _algo_env(metric)
    start = time.monotonic()

    try:
        cat = subprocess.Popen(
            ["cat", transformed_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=preexec,
        )
    except OSError as e:
        return {
            "status": "spawn_error",
            "wall_seconds": 0.0,
            "exit_code": None,
            "generator_exit_code": None,
            "metrics": None,
            "stderr": "cat spawn failed: {}".format(e),
        }

    # When max_operations is set, interpose head between cat and the algorithm.
    # +1 accounts for the header line, which is not an operation.
    feeder_stdout = cat.stdout
    head = None
    if max_operations is not None:
        try:
            head = subprocess.Popen(
                ["head", "-n", str(max_operations + 1)],
                stdin=cat.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                preexec_fn=preexec,
            )
        except OSError as e:
            cat.kill()
            try:
                cat.communicate(timeout=5)
            except Exception:
                pass
            return {
                "status": "spawn_error",
                "wall_seconds": 0.0,
                "exit_code": None,
                "generator_exit_code": None,
                "metrics": None,
                "stderr": "head spawn failed: {}".format(e),
            }
        feeder_stdout = head.stdout

    try:
        algo = subprocess.Popen(
            [executable, str(k), str(eps)],
            stdin=feeder_stdout,
            stdout=(_stdout_fd if _stdout_fd is not None else subprocess.DEVNULL),
            stderr=subprocess.PIPE,
            preexec_fn=preexec,
            env=algo_env,
        )
    except OSError as e:
        if _stdout_fd is not None:
            try:
                os.close(_stdout_fd)
            except OSError:
                pass
        if head is not None:
            head.kill()
            try:
                head.communicate(timeout=5)
            except Exception:
                pass
        cat.kill()
        try:
            cat.communicate(timeout=5)
        except Exception:
            pass
        return {
            "status": "spawn_error",
            "wall_seconds": 0.0,
            "exit_code": None,
            "generator_exit_code": None,
            "metrics": None,
            "stderr": "algorithm spawn failed: {}".format(e),
        }

    # Close parent copies of pipe ends so SIGPIPE propagates correctly.
    cat.stdout.close()
    if head is not None:
        head.stdout.close()
    if _stdout_fd is not None:
        try:
            os.close(_stdout_fd)   # the child holds its own dup now
        except OSError:
            pass

    timed_out = False
    algo_stderr = b""
    try:
        _, algo_stderr = algo.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        algo.kill()
        if head is not None:
            head.kill()
        cat.kill()
        try:
            _, algo_stderr = algo.communicate(timeout=10)
        except Exception:
            algo_stderr = b""

    # Drain head (if present) then cat.
    head_rc = None
    head_err = ""
    if head is not None:
        head_stderr = b""
        try:
            _, head_stderr = head.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            head.kill()
            try:
                _, head_stderr = head.communicate(timeout=5)
            except Exception:
                head_stderr = b""
        head_rc = head.returncode
        head_err = head_stderr.decode("utf-8", errors="replace") if head_stderr else ""

    cat_stderr = b""
    try:
        _, cat_stderr = cat.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        cat.kill()
        try:
            _, cat_stderr = cat.communicate(timeout=5)
        except Exception:
            cat_stderr = b""

    wall = time.monotonic() - start
    algo_rc = algo.returncode
    cat_rc = cat.returncode
    algo_err = algo_stderr.decode("utf-8", errors="replace") if algo_stderr else ""
    cat_err = cat_stderr.decode("utf-8", errors="replace") if cat_stderr else ""

    metrics = parse_instrumentation(algo_err)

    # SIGPIPE (-13) on cat or head is benign: head closed the pipe after N
    # lines, and cat got a broken pipe as a result. Both are expected.
    cat_failed = (cat_rc is not None and cat_rc != 0 and cat_rc != -13)
    head_failed = (head_rc is not None and head_rc != 0 and head_rc != -13) \
        if head is not None else False

    if timed_out:
        status = "timeout"
    elif algo_rc != 0:
        status = "crashed"
    elif cat_failed or head_failed:
        status = "generator_failed"
    elif metrics is None:
        status = "no_metrics"
    else:
        status = "ok"

    if status == "ok":
        combined_stderr = ""
    else:
        combined_stderr = algo_err
        if head_err.strip():
            combined_stderr += "\n--- head stderr (exit {}) ---\n{}".format(
                head_rc, head_err
            )
        if cat_err.strip():
            combined_stderr += "\n--- cat stderr (exit {}) ---\n{}".format(
                cat_rc, cat_err
            )

    return {
        "status": status,
        "wall_seconds": wall,
        "exit_code": algo_rc,
        "generator_exit_code": cat_rc,
        "metrics": metrics,
        "stderr": combined_stderr,
    }


def run_task_realworld(task):
    result = run_one_realworld(
        executable=task["executable"],
        transformed_file=task["transformed_file"],
        k=task["k"],
        eps=task["eps"],
        timeout=task["timeout"],
        mem_limit=task["mem_limit"],
        max_operations=task.get("max_operations"),
        metric=task.get("metric", DEFAULT_METRIC),
    )
    result["seed"] = task["seed"]
    result["params"] = task["params"]
    return task, result


# --------------------------------------------------------------------------
# Config -> task list
# --------------------------------------------------------------------------

def load_config(config_path):
    with open(config_path, "r") as f:
        config = json.load(f)
    if "sweep_array" not in config:
        raise ValueError(
            "config {} is missing the 'sweep_array' key".format(config_path)
        )
    return config


def _as_list(x):
    """Normalize a scalar-or-list config field into a list."""
    if x is None:
        return [None]
    if isinstance(x, list):
        return x if x else [None]
    return [x]


def resolve_algorithm_sources(config, project_dir):
    """Build a map name -> source_path honoring the config's top-level
    ``algorithms`` list when present.

    Two config styles are accepted:
      * Rich: top-level ``algorithms`` is a list of dicts, each with
        ``name`` and ``source`` (path relative to project_dir, e.g.
        ``code/Ours2eps.cpp``). The sweep refers to names from this list.
      * Lean: no top-level ``algorithms`` list. Sweep names are treated
        as both the source basename and the executable name.
    """
    algo_decls = config.get("algorithms")
    sources = {}
    if isinstance(algo_decls, list) and algo_decls and isinstance(algo_decls[0], dict):
        for entry in algo_decls:
            if "name" not in entry or "source" not in entry:
                raise ValueError(
                    "each entry in top-level 'algorithms' needs 'name' "
                    "and 'source' fields; got: {}".format(entry)
                )
            src = entry["source"]
            if not os.path.isabs(src):
                src = os.path.join(project_dir, src)
            sources[entry["name"]] = src
    return sources


def build_algorithms(names, source_map, project_dir, build_dir,
                     compiler, compile_flags, includes):
    """Compile every distinct algorithm referenced in the sweep.

    *names* are the algorithm identifiers referenced by ``sweep["algorithms"]``.
    *source_map* (from resolve_algorithm_sources) maps a name to its source
    path when the rich config style was used; for any name not in the map
    we fall back to ``<project_dir>/<name>.cpp``.
    """
    os.makedirs(build_dir, exist_ok=True)
    built = {}
    for name in names:
        if name in built:
            continue
        src = source_map.get(name) or os.path.join(project_dir, name + ".cpp")
        if not os.path.isfile(src):
            raise FileNotFoundError(
                "source for algorithm '{}' not found: {} "
                "(check the 'source' field of the algorithms section "
                "in your sweep config)".format(name, src)
            )
        exe = os.path.join(build_dir, name)
        cmd = [compiler] + list(compile_flags)
        for inc in includes:
            cmd += ["-I", inc]
        cmd += [src, "-o", exe]
        print("[build] " + " ".join(cmd), flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            raise RuntimeError("failed to compile {}".format(src))
        built[name] = exe
    return built


def resolve_generator_path(config, project_dir):
    """Return the absolute path to generator.py based on the config's
    ``generator`` field, falling back to <project_dir>/generator.py."""
    gen = config.get("generator", GENERATOR_SCRIPT)
    if not os.path.isabs(gen):
        gen = os.path.join(project_dir, gen)
    return gen


def resolve_dataset(dataset_name, project_dir):
    """Return the dataset entry from REAL_WORLD_DATASETS with absolute paths."""
    if dataset_name not in REAL_WORLD_DATASETS:
        raise ValueError(
            "unknown dataset '{}'; known datasets are: {}".format(
                dataset_name, list(REAL_WORLD_DATASETS.keys())
            )
        )
    entry = dict(REAL_WORLD_DATASETS[dataset_name])
    for key in ("input_file", "transformed_file"):
        p = entry[key]
        if not os.path.isabs(p):
            entry[key] = os.path.join(project_dir, p)
    return entry


def ensure_datasets_prepared(config, generator_path, project_dir, force_rerun=False):
    """Parse any real-world datasets referenced in the sweep config.

    Called once in main() before tasks are enumerated. Checks whether the
    transformed file already exists; if not (or if force_rerun is set) calls
    generator.py with --real-world-data to produce it.

    Returns a dict mapping dataset_name -> resolved entry (with absolute paths),
    so enumerate_tasks() can use it without re-resolving.
    """
    resolved = {}
    for sweep in config["sweep_array"]:
        dataset_name = sweep.get("dataset")
        if not dataset_name or dataset_name in resolved:
            continue

        entry = resolve_dataset(dataset_name, project_dir)
        resolved[dataset_name] = entry

        transformed = entry["transformed_file"]
        needs_run = force_rerun or not os.path.exists(transformed)

        if not needs_run:
            print("[arena] dataset '{}': transformed file already present at {}".format(
                dataset_name, transformed), flush=True)
            continue

        input_file = entry["input_file"]
        if not os.path.exists(input_file):
            raise FileNotFoundError(
                "dataset '{}': raw input file not found at {} "
                "(download it first or update dataset_config.py)".format(
                    dataset_name, input_file)
            )

        print("[arena] dataset '{}': parsing {} -> {}".format(
            dataset_name, input_file, transformed), flush=True)

        cmd = [
            sys.executable, generator_path,
            "--real-world-data", entry["real_world_data"],
            "--input-file",      input_file,
            "--file_path",       transformed,
        ]
        if force_rerun:
            cmd.append("--force-rerun")

        rc = subprocess.call(cmd)
        if rc != 0:
            raise RuntimeError(
                "dataset '{}': generator parser exited with code {}".format(
                    dataset_name, rc)
            )
        print("[arena] dataset '{}': done".format(dataset_name), flush=True)

    return resolved


def make_gen_args(n, d, seed, opts, mna, H, mode=None):
    """Build the argv tail passed to generator.py for one cell.

    *mode* selects the coordinate distribution ("uniform" or
    "bateni_adversarial"). When None it is omitted entirely so generator.py
    falls back to its own default ("uniform"), keeping argv byte-identical to
    the pre-mode behaviour. The adversarial-only HST knobs --branching/--gap
    are read from *opts* and forwarded only when mode == "bateni_adversarial".
    """
    args = [
        "-n", str(n),
        "-d", str(d),
        "--seed", str(seed),
        "--file_path", "-",
        "--announce-deletions",
        "--with-lifetimes",
        "--query-mode", str(opts.get("query_mode", "none")),
        "--query-density", str(opts.get("query_density", 0.1)),
    ]
    if mna is not None:
        args += ["--max-n-active", str(mna)]
    if H is not None and H >= 0:
        args += ["-H", str(H)]
    if mode is not None:
        args += ["--mode", str(mode)]
        if mode == "bateni_adversarial":
            branching = opts.get("branching")
            gap = opts.get("gap")
            if branching is not None:
                args += ["--branching", str(branching)]
            if gap is not None:
                args += ["--gap", str(gap)]
    return args


def _augment_algorithms_for_scoring(sweep):
    """Return (algorithms, measure, baseline) for a sweep, force-including the
    baseline in the algorithm set for approximation sweeps so the cache is
    always populated even if the user listed only their own algorithm."""
    algorithms = list(sweep["algorithms"])
    measure = sweep.get("measure", "performance")
    baseline = sweep.get("baseline")
    if measure == "approximation" and baseline and baseline not in algorithms:
        algorithms = [baseline] + algorithms
    return algorithms, measure, baseline


def _score_meta(measure, baseline, algo, param_key, seed, cache_dir,
                max_operations=None):
    """Build the per-task ``score`` dict, or None for performance cells."""
    if measure != "approximation":
        return None
    cell_key = "{}__seed{}".format(param_key, "none" if seed is None else seed)
    return {
        "is_baseline": (algo == baseline),
        "baseline": baseline,
        "cell_key": cell_key,
        "cache_dir": cache_dir,
        "max_operations": max_operations,
    }


def enumerate_tasks(config, executables, generator_path,
                    mem_limit, timeout, resolved_datasets=None,
                    cache_dir=None):
    """Yield one task dict per (algo, n, k, d, eps, mna, seed) cell.

    Sweep entries with a ``"dataset"`` key are treated as real-world runs:
    n/d/seed are ignored and tasks use the cat pipeline instead of the
    generator pipeline. resolved_datasets maps dataset_name -> entry dict
    (produced by ensure_datasets_prepared).
    """
    resolved_datasets = resolved_datasets or {}

    for sweep in config["sweep_array"]:
        algorithms, measure, baseline = _augment_algorithms_for_scoring(sweep)
        k_values = _as_list(sweep.get("k"))
        eps_values = _as_list(sweep.get("eps"))

        # ---- real-world branch ----
        dataset_name = sweep.get("dataset")
        if dataset_name:
            # Synthetic-only keys are meaningless for real-world entries and
            # likely signal a misconfigured config; reject them immediately.
            forbidden = {"n", "d", "seeds"} & sweep.keys()
            if forbidden:
                raise ValueError(
                    "sweep entry with dataset='{}' must not contain synthetic "
                    "parameters {}; remove them or split into a separate sweep "
                    "entry.".format(dataset_name, sorted(forbidden))
                )

            entry = resolved_datasets[dataset_name]
            transformed = entry["transformed_file"]
            d = entry["d"]
            opts = sweep.get("options", {}) or {}
            n_runs = sweep.get("n_runs", 1)
            max_operations = opts.get("max_operations")
            metric = opts.get("metric", DEFAULT_METRIC)
            if metric not in VALID_METRICS:
                raise ValueError(
                    "options.metric '{}' is not one of {}".format(metric, VALID_METRICS)
                )

            for k in k_values:
                for eps in eps_values:
                    for algo in algorithms:
                        if algo not in executables:
                            continue
                        max_op_suffix = "" if max_operations is None \
                            else "_maxop{}".format(max_operations)
                        metric_suffix = "" if metric == DEFAULT_METRIC \
                            else "_{}".format(metric)
                        param_key = "rw_{}_k{}_eps{}{}{}".format(
                            dataset_name, k, eps, max_op_suffix, metric_suffix)
                        params = {
                            "dataset": dataset_name,
                            "k": k, "d": d, "eps": eps,
                            "max_operations": max_operations,
                            "metric": metric,
                            "n": None, "max_n_active": None, "H": None, "mode": None,
                        }
                        for i in range(n_runs):
                            yield {
                                "task_type":        "realworld",
                                "algo":             algo,
                                "executable":       executables[algo],
                                "transformed_file": transformed,
                                "generator_path":   None,
                                "gen_args":         None,
                                "k":                k,
                                "eps":              eps,
                                "timeout":          timeout,
                                "mem_limit":        mem_limit,
                                "seed":             None,
                                "max_operations":   max_operations,
                                "metric":           metric,
                                "param_key":        param_key,
                                "params":           params,
                                "score":            _score_meta(
                                    measure, baseline, algo, param_key, None,
                                    cache_dir, max_operations),
                            }
        

        # ---- synthetic branch ----
        else:
            n_values = _as_list(sweep.get("n"))
            d_values = _as_list(sweep.get("d"))
            seeds = sweep.get("seeds", [0])
            n_runs = sweep.get("n_runs", 1)
            if isinstance(seeds, int):
                seeds = list(range(seeds))
            opts = sweep.get("options", {}) or {}
            mna_values = _as_list(opts.get("max_n_active"))
            H_values = _as_list(opts.get("H"))
            mode_values = _as_list(opts.get("mode"))
            metric = opts.get("metric", DEFAULT_METRIC)
            if metric not in VALID_METRICS:
                raise ValueError(
                    "options.metric '{}' is not one of {}".format(metric, VALID_METRICS)
                )
            for m in mode_values:
                if m is not None and m not in VALID_MODES:
                    raise ValueError(
                        "options.mode '{}' is not one of {}".format(m, VALID_MODES)
                    )
            if "bateni_adversarial" in mode_values:
                b = opts.get("branching")
                g = opts.get("gap")
                if b is not None and g is not None and g <= b:
                    raise ValueError(
                        "options.gap ({}) must be > options.branching ({}) for "
                        "bateni_adversarial".format(g, b)
                    )

            for n in n_values:
                for k in k_values:
                    for d in d_values:
                        for eps in eps_values:
                            for mode in mode_values:
                                mode_suffix = "" if (mode is None or mode == "uniform") \
                                    else "_{}".format(mode)
                                for mna in mna_values:
                                    mna_suffix = "" if mna is None else "_mna{}".format(mna)
                                    for H in H_values:
                                        for algo in algorithms:
                                            if algo not in executables:
                                                continue
                                            H_suffix = "" if (H is None or H == -1) else "_H{}".format(H)
                                            metric_suffix = "" if metric == DEFAULT_METRIC \
                                                else "_{}".format(metric)
                                            param_key = "n{}_k{}_d{}_eps{}{}{}{}{}".format(
                                                n, k, d, eps, mna_suffix, H_suffix, mode_suffix,
                                                metric_suffix
                                            )
                                            params = {
                                                "n": n, "k": k, "d": d, "eps": eps,
                                                "max_n_active": mna, "H": H, "mode": mode,
                                                "metric": metric,
                                            }
                                            for seed in seeds:
                                                gen_args = make_gen_args(n, d, seed, opts, mna, H, mode)
                                                for i in range(n_runs):
                                                    yield {
                                                        "task_type":      "synthetic",
                                                        "algo":           algo,
                                                        "executable":     executables[algo],
                                                        "generator_path": generator_path,
                                                        "gen_args":       gen_args,
                                                        "k":              k,
                                                        "eps":            eps,
                                                        "timeout":        timeout,
                                                        "mem_limit":      mem_limit,
                                                        "seed":           seed,
                                                        "metric":         metric,
                                                        "param_key":      param_key,
                                                        "params":         params,
                                                        "score":          _score_meta(
                                                            measure, baseline, algo,
                                                            param_key, seed, cache_dir),
                                                    }


# --------------------------------------------------------------------------
# Results aggregation
# --------------------------------------------------------------------------

def empty_results():
    return {}


def record(results, task, run_result):
    bucket = results.setdefault(task["algo"], {})
    runs = bucket.setdefault(task["param_key"], [])
    runs.append({
        "seed": task["seed"],
        "params": task["params"],
        "status": run_result["status"],
        "wall_seconds": run_result["wall_seconds"],
        "exit_code": run_result["exit_code"],
        "generator_exit_code": run_result.get("generator_exit_code"),
        "metrics": run_result["metrics"],
        "stderr": run_result["stderr"],
    })


def write_results(results, config, results_dir, results_file):
    """Append this run to results.json in the list-of-payloads format
    data_visualizer.py expects.

    Each arena invocation appends one payload object containing the config
    used and the per-algorithm results, so previous runs are preserved.
    If the file does not exist yet (or is empty / malformed) it is created
    fresh; if it contains the legacy bare-object format it is migrated.
    """
    os.makedirs(results_dir, exist_ok=True)
    path = os.path.join(results_dir, results_file)

    existing = []
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                existing = data
            elif isinstance(data, dict):
                existing = [data]
        except json.JSONDecodeError:
            print("[arena] WARNING: results file malformed; starting fresh",
                  flush=True)
            existing = []

    payload = {
        "config": config,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results": results,
    }
    existing.append(payload)

    with open(path, "w") as f:
        json.dump(existing, f, indent=2)
    return path


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Run the dynamic k-center benchmark sweep."
    )
    parser.add_argument(
        "--config",
        default=os.path.join(PROJECT_DIR, DEFAULT_CONFIG),
        help="Path to the sweep config JSON (default: %(default)s)",
    )
    parser.add_argument(
        "--n_cores",
        type=int,
        default=1,
        help="Number of parallel cells to run at once (default: 1)",
    )
    parser.add_argument(
        "--total_memory_gb",
        type=float,
        default=8.0,
        help="Total memory budget across all cores in GB; each subprocess "
             "is capped at total/n_cores via RLIMIT_AS (default: 8)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help="Per-cell wall-clock timeout in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--project_dir",
        default=PROJECT_DIR,
        help="Root of the project tree (default: %(default)s)",
    )
    args = parser.parse_args()

    project_dir = os.path.abspath(args.project_dir)
    config = load_config(args.config)

    # Resolve all path/build settings from the config, falling back to
    # sensible defaults when a field is absent.
    build_dir = os.path.join(
        project_dir, config.get("build_dir", BUILD_DIR)
    )
    results_path_rel = config.get(
        "results_path", os.path.join(RESULTS_DIR, RESULTS_FILE)
    )
    results_path = os.path.join(project_dir, results_path_rel) \
        if not os.path.isabs(results_path_rel) else results_path_rel
    results_dir = os.path.dirname(results_path) or project_dir
    results_filename = os.path.basename(results_path)

    compiler = config.get("compiler", "g++")
    compile_flags = config.get("compile_flags", ["-O3", "-std=c++17"])
    # -I project_dir lets `#include "shared_functions.h"` work when sources
    # live in a subdirectory. The directories of any declared shared
    # headers are added too so config-style "code/shared_functions.h" works.
    includes = [project_dir]
    for h in config.get("shared_headers", []):
        h_abs = h if os.path.isabs(h) else os.path.join(project_dir, h)
        h_dir = os.path.dirname(h_abs)
        if h_dir and h_dir not in includes:
            includes.append(h_dir)

    if args.n_cores < 1:
        parser.error("--n_cores must be >= 1")
    if args.total_memory_gb <= 0:
        mem_limit = 0  # disabled
    else:
        mem_limit = int(args.total_memory_gb * (1024 ** 3) / args.n_cores)

    # Distinct algorithms referenced anywhere in the sweep, including any
    # baseline auto-added for approximation sweeps (so it gets compiled).
    all_algos = []
    seen = set()
    for sweep in config["sweep_array"]:
        algos, _, _ = _augment_algorithms_for_scoring(sweep)
        for a in algos:
            if a not in seen:
                seen.add(a)
                all_algos.append(a)

    source_map = resolve_algorithm_sources(config, project_dir)

    # Validate approximation sweeps up front so a misconfig fails before any
    # compilation or runs rather than producing baseline_missing cells.
    for sweep in config["sweep_array"]:
        measure = sweep.get("measure", "performance")
        if measure not in VALID_MEASURES:
            raise ValueError("sweep 'measure' must be one of {}; got {!r}".format(
                VALID_MEASURES, measure))
        if measure != "approximation":
            continue
        baseline = sweep.get("baseline")
        if not baseline:
            raise ValueError(
                "approximation sweep requires a 'baseline' algorithm name "
                "(e.g. \"baseline\": \"gonzales\").")
        if baseline not in source_map and not os.path.isfile(
                os.path.join(project_dir, baseline + ".cpp")):
            raise ValueError(
                "baseline '{}' has no source: declare it in the top-level "
                "'algorithms' list.".format(baseline))
        qm = (sweep.get("options", {}) or {}).get("query_mode", "none")
        if not sweep.get("dataset") and qm == "none":
            raise ValueError(
                "approximation sweep needs queries: set options.query_mode to "
                "'every' or 'random' (got 'none', so no solution is ever "
                "emitted to score).")

    executables = build_algorithms(
        all_algos, source_map, project_dir, build_dir,
        compiler, compile_flags, includes,
    )

    generator_path = resolve_generator_path(config, project_dir)
    if not os.path.isfile(generator_path):
        raise FileNotFoundError(
            "generator.py not found at {} (check the 'generator' field "
            "in your sweep config)".format(generator_path)
        )

    # Parse any real-world datasets referenced in the sweep before spawning
    # tasks. This runs the generator parser once per dataset (not once per
    # cell) and is skipped entirely when all sweep entries are synthetic.
    force_rerun = config.get("force_rerun", False)
    resolved_datasets = ensure_datasets_prepared(
        config, generator_path, project_dir, force_rerun=force_rerun
    )

    cache_dir = os.path.join(results_dir, BASELINE_CACHE_DIRNAME)

    tasks = list(enumerate_tasks(
        config, executables, generator_path, mem_limit, args.timeout,
        resolved_datasets=resolved_datasets, cache_dir=cache_dir,
    ))
    total = len(tasks)
    if total == 0:
        print("[arena] no tasks to run; check the sweep config.", flush=True)
        return

    print("[arena] {} tasks; n_cores={}; mem_cap_per_proc={} bytes ({:.2f} GB)"
          .format(total, args.n_cores, mem_limit, mem_limit / (1024 ** 3)),
          flush=True)

    results = empty_results()

    # Two-phase scheduling: every approximation cell needs its baseline's
    # per-query radius vector cached on disk before it runs. ProcessPoolExecutor
    # workers don't share memory, so we drain ALL baseline cells (phase 1)
    # before submitting any dependent cell (phase 2). Performance-only sweeps
    # have no baseline cells, so phase 1 is empty and behaviour is unchanged.
    baseline_tasks = [t for t in tasks
                      if t.get("score") and t["score"]["is_baseline"]]
    other_tasks = [t for t in tasks
                   if not (t.get("score") and t["score"]["is_baseline"])]

    done = [0]
    if baseline_tasks:
        os.makedirs(cache_dir, exist_ok=True)
        print("[arena] phase 1: {} baseline cell(s)".format(len(baseline_tasks)),
              flush=True)
        _execute_batch(baseline_tasks, results, args, total, done)
        print("[arena] phase 2: {} algorithm cell(s)".format(len(other_tasks)),
              flush=True)
    _execute_batch(other_tasks, results, args, total, done)

    out_path = write_results(results, config, results_dir, results_filename)
    print("[arena] wrote {}".format(out_path), flush=True)


def _execute_batch(tasks, results, args, total, done):
    """Run a list of tasks (sequential or pooled) and record into results.

    *done* is a single-element list used as a shared mutable counter so the
    "[run i/total]" numbering is continuous across the two scheduling phases.
    """
    if not tasks:
        return
    if args.n_cores == 1:
        for task in tasks:
            t0 = time.monotonic()
            _, run_result = run_task(task)
            elapsed = time.monotonic() - t0
            record(results, task, run_result)
            done[0] += 1
            print("[run {}/{}] {:<14} {:<30} seed={} -> {} | Elapsed: {}".format(
                done[0], total, task["algo"], task["param_key"],
                task["seed"] if task["seed"] is not None else "N/A",
                run_result["status"], format_duration(elapsed),
            ), flush=True)
    else:
        future_to_task = {}
        with cf.ProcessPoolExecutor(max_workers=args.n_cores) as ex:
            for task in tasks:
                fut = ex.submit(run_task, task)
                future_to_task[fut] = task
            for fut in cf.as_completed(future_to_task):
                task = future_to_task[fut]
                try:
                    _, run_result = fut.result()
                except Exception as e:
                    run_result = {
                        "status": "worker_error", "wall_seconds": 0.0,
                        "exit_code": None, "metrics": None,
                        "stderr": "worker exception: {}".format(e),
                    }
                record(results, task, run_result)
                done[0] += 1
                print("[run {}/{}] {:<14} {:<30} seed={} -> {} | Elapsed: {}".format(
                    done[0], total, task["algo"], task["param_key"],
                    task["seed"] if task["seed"] is not None else "N/A",
                    run_result["status"],
                    format_duration(run_result.get("wall_seconds", 0.0)),
                ), flush=True)


if __name__ == "__main__":
    main()