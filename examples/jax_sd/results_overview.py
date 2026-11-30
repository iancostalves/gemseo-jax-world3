"""Run-time / iteration comparison across the three World3 optimization examples.

The three *single-objective* examples -- calibration, HWI, and EF -- each run
BOTH variants:

* ``bau``        -- a single start of the base gradient algorithm from the
                    World3 BAU (nominal/calibrated) point;
* ``multistart`` -- GEMSEO ``MultiStart`` (OpenTURNS optimized LHS).

The *multi-objective* Pareto front runs the ``bau`` variant only: GEMSEO's mNBI
does not accept a MultiStart sub-optimiser (the internal NBI scalar parameter is
unbounded and cannot be LHS-sampled), so there is no MultiStart variant.

Each (example, variant) is executed in its own subprocess so JAX/XLA caches do
not bleed across runs and inflate later timings.  The GEMSEO scenario is captured
non-invasively by monkey-patching ``create_scenario`` in the target module.

Usage
-----
    python results_overview.py                          # run all pairs, write table
    python results_overview.py --run-one hwi multistart # one pair (child mode)
"""
from __future__ import annotations

import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_HERE, "..", "..", "src"))
for _p in (_SRC, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Run settings (overridable via RO_* environment variables).
# ---------------------------------------------------------------------------
SINGLE_MAX_ITER = int(os.environ.get("RO_SINGLE_MAX_ITER", 500))
PARETO_N_SUB = int(os.environ.get("RO_PARETO_N_SUB", 16))  # +2 anchors => 18 points
PARETO_SUB_MAX_ITER = int(os.environ.get("RO_PARETO_SUB_MAX_ITER", 500))
os.environ.setdefault("WORLD3_N_START", os.environ.get("RO_N_START", "15"))

EXAMPLES = ["calibration", "hwi", "ef", "pareto"]
VARIANTS = ["bau", "multistart"]
# Single-objective examples run both variants; the multi-objective Pareto runs
# only ``bau`` (mNBI has no MultiStart sub-optimiser -- see module docstring).
PAIRS = [(e, v) for e in EXAMPLES for v in VARIANTS
         if not (e == "pareto" and v == "multistart")]

META = {
    "calibration": dict(label="Calibration", base_algo="L-BFGS-B",
                        objective="normalised SSE vs data (22 targets)"),
    "hwi":         dict(label="HWI optimum", base_algo="SLSQP",
                        objective="max discounted HWI x pop"),
    "ef":          dict(label="EF optimum", base_algo="SLSQP",
                        objective="min discounted EF"),
    "pareto":      dict(label="EF-HWI Pareto", base_algo="mNBI / NLOPT_SLSQP",
                        objective="vector (obj_ef, obj_hwi)"),
}


# ===========================================================================
# Child mode: run ONE (example, variant) and emit a JSON metrics line.
# ===========================================================================
def _patch_capture(mod, captured):
    orig = mod.create_scenario

    def patched(*args, **kwargs):
        scenario = orig(*args, **kwargs)
        captured.append(scenario)
        return scenario

    mod.create_scenario = patched


def run_one(name, variant):
    ms = (variant == "multistart")
    captured = []

    t0 = time.perf_counter()
    if name == "calibration":
        import world3_calibration as mod
        _patch_capture(mod, captured)
        mod.main(multistart=ms)
    elif name in ("hwi", "ef"):
        import world3_multi_opt_simulation as mod
        _patch_capture(mod, captured)
        if name == "hwi":
            mod.run_scenario_hwi(max_iter=SINGLE_MAX_ITER, multistart=ms)
        else:
            mod.run_scenario_ef(max_iter=SINGLE_MAX_ITER, multistart=ms)
    elif name == "pareto":
        import world3_pareto_simulation as mod
        _patch_capture(mod, captured)
        mod.run_pareto_scenario(
            n_sub_optim=PARETO_N_SUB,
            sub_optim_max_iter=PARETO_SUB_MAX_ITER,
        )
    else:
        raise ValueError(f"unknown example {name!r}")
    wall = time.perf_counter() - t0

    if not captured:
        raise RuntimeError("no GEMSEO scenario was captured")
    scenario = captured[-1]

    # design-variable count (total and free)
    try:
        ds = scenario.design_space
    except Exception:
        ds = scenario.formulation.optimization_problem.design_space
    import numpy as _np
    n_design = int(ds.dimension)
    n_free = None
    try:
        lb = _np.asarray(ds.get_lower_bounds(), dtype=float).ravel()
        ub = _np.asarray(ds.get_upper_bounds(), dtype=float).ravel()
        n_free = int(_np.sum(ub > lb))
    except Exception:
        pass

    # function evaluations (database size) and best objective / status
    problem = scenario.formulation.optimization_problem
    try:
        n_evals = int(len(problem.database))
    except Exception:
        n_evals = None
    f_opt, status, message = None, None, None
    try:
        res = scenario.optimization_result
        fo = getattr(res, "f_opt", None)
        if fo is not None:
            try:
                f_opt = float(fo)
            except (TypeError, ValueError):
                f_opt = [float(v) for v in fo]
        status = getattr(res, "status", None)
        message = getattr(res, "message", None)
    except Exception:
        pass

    return dict(example=name, variant=variant,
                base_algo=META[name]["base_algo"],
                n_design=n_design, n_free=n_free, n_evals=n_evals,
                wall_s=wall, f_opt=f_opt, status=status, message=message)


# ===========================================================================
# Parent mode: spawn one subprocess per (example, variant) pair, tabulate.
# ===========================================================================
def _fmt(v, spec=""):
    if v is None:
        return "-"
    if isinstance(v, list):
        return "[" + ", ".join(format(x, ".3g") for x in v) + "]"
    return format(v, spec) if spec else str(v)


def _status_str(r):
    msg = (r.get("message") or "").strip()
    low = msg.lower()
    if "maximum number of iterations" in low:
        return "max-iter"
    if "successive iterates of the objective" in low:
        return "converged (ftol)"
    if "successive iterates of the design" in low:
        return "converged (xtol)"
    if not msg:
        return "converged"
    return msg if len(msg) <= 32 else msg[:29] + "..."


def build_table(records, store_dir):
    cols = ["Example", "Variant", "Base algo", "Free / total dv",
            "Iters (evals)", "Wall (s)", "Final objective", "Status"]
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for ex in EXAMPLES:
        for var in VARIANTS:
            r = next((x for x in records if x.get("example") == ex
                      and x.get("variant") == var), None)
            if r is None:
                continue
            if "error" in r:
                lines.append("| " + " | ".join([
                    META[ex]["label"], var, META[ex]["base_algo"],
                    "ERROR", "ERROR", "ERROR", "ERROR", str(r["error"])[:40]]) + " |")
                continue
            nf = r.get("n_free")
            nf = nf if nf is not None else "-"
            lines.append("| " + " | ".join([
                META[ex]["label"], var, r.get("base_algo", "-"),
                f"{nf} / {_fmt(r.get('n_design'))}",
                _fmt(r.get("n_evals")),
                _fmt(r.get("wall_s"), ".1f"),
                _fmt(r.get("f_opt"), ".4g"),
                _status_str(r),
            ]) + " |")
    footnote = (
        f"\n_Run settings_: MultiStart n_start={os.environ.get('WORLD3_N_START')} "
        f"(single-objective examples only); HWI/EF SLSQP max_iter={SINGLE_MAX_ITER}; "
        f"Pareto mNBI n_sub_optim={PARETO_N_SUB} (+2 anchors = {PARETO_N_SUB + 2} points), "
        f"single-start NLOPT_SLSQP sub_optim_max_iter={PARETO_SUB_MAX_ITER} "
        f"(mNBI has no MultiStart sub-optimiser, so the Pareto front has no MultiStart variant). "
        f"Iters = unique points in the GEMSEO database (mNBI total spans all sub-problems). "
        f"Wall time includes JIT compilation; each run executed in its own subprocess.\n"
    )
    md = "# World3 optimization examples - MultiStart vs BAU comparison\n\n" + \
        "\n".join(lines) + "\n" + footnote
    with open(os.path.join(store_dir, "comparison.md"), "w", encoding="utf-8") as f:
        f.write(md)

    csv_cols = ["example", "variant", "base_algo", "n_free", "n_design",
                "n_evals", "wall_s", "f_opt", "status"]
    csv_lines = [",".join(csv_cols)]
    for r in records:
        csv_lines.append(",".join(str(x) for x in [
            r.get("example", ""), r.get("variant", ""), r.get("base_algo", ""),
            r.get("n_free", ""), r.get("n_design", ""), r.get("n_evals", ""),
            _fmt(r.get("wall_s"), ".3f"),
            json.dumps(r.get("f_opt")) if r.get("f_opt") is not None else "",
            _status_str(r) if "error" not in r else "ERROR",
        ]))
    with open(os.path.join(store_dir, "comparison.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(csv_lines) + "\n")
    return md


def main():
    import subprocess
    store_dir = os.path.join(_HERE, "results_overview")
    os.makedirs(store_dir, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1")
    env["PYTHONPATH"] = os.pathsep.join([_SRC, _HERE, env.get("PYTHONPATH", "")])

    records = []
    json_path = os.path.join(store_dir, "records.json")
    for (ex, var) in PAIRS:
        print(f"\n{'=' * 70}\n[results_overview] running: {ex} / {var}\n{'=' * 70}", flush=True)
        cp = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--run-one", ex, var],
            cwd=_HERE, env=env, capture_output=True, text=True,
        )
        marker = "RESULTS_JSON "
        payload = None
        for ln in cp.stdout.splitlines():
            if ln.startswith(marker):
                payload = json.loads(ln[len(marker):])
        if payload is None:
            print(f"[results_overview] {ex}/{var}: NO RESULT. tail:")
            print(cp.stdout[-1200:]); print(cp.stderr[-1200:])
            payload = dict(example=ex, variant=var, error="no result")
        else:
            print(f"[results_overview] {ex}/{var}: evals={payload.get('n_evals')} "
                  f"wall={_fmt(payload.get('wall_s'), '.1f')}s "
                  f"f_opt={_fmt(payload.get('f_opt'), '.4g')}")
        records.append(payload)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

    md = build_table(records, store_dir)
    print("\n\n" + md)
    print(f"[results_overview] wrote comparison.{{md,csv}} + records.json in {store_dir}")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--run-one":
        ex, var = sys.argv[2], sys.argv[3]
        try:
            res = run_one(ex, var)
            print("RESULTS_JSON " + json.dumps(res), flush=True)
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("RESULTS_JSON " + json.dumps(dict(example=ex, variant=var, error=str(exc))),
                  flush=True)
    else:
        main()
