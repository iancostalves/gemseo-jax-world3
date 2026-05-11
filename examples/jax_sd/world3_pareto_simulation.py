# Copyright 2023 IRT Saint Exupéry
# Copyright 2023 ISAE-SUPAERO
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Lesser General Public
# License version 3 as published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
# Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program; if not, write to the Free Software Foundation,
# Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301, USA.
# Contributors:
#    INITIAL AUTHORS - initial API and implementation and/or
#                      initial documentation
#        :author:   Ian Costa-Alves
#                   PIE group
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""World3 multi-objective Pareto optimisation: HWI vs EF trade-off.

Traces the Pareto front between two competing World3 objectives:

- Maximise the cumulative time-discounted Human Welfare Index (HWI)
- Minimise the cumulative time-discounted Ecological Footprint (EF)

Both are formulated as *minimisation* objectives for the solver:

- ``obj_hwi`` = −Σ discount(t)·HWI(t)   (minimising → maximises HWI)
- ``obj_ef``  =  Σ discount(t)·EF(t)    (minimising → minimises EF)

The discount weights use an annual discount rate of 2 % (same as the
single-objective scenarios in :mod:`world3_multi_opt_simulation`).

The exploration of the Pareto front uses GEMSEO's **mNBI** (modified Normal
Boundary Intersection) algorithm.  Each NBI sub-problem is solved with the
**SLSQP** method, which natively handles the bound and linear inequality
constraints present in the World3 control-variable problem.

Three control variables drive the optimisation (piecewise-linear trajectories
with one value per decade):

Agriculture : fioaa
Capital     : fioac, fioas

A feasibility constraint ``fioaa + fioac + fioas <= 1.0`` is enforced at
every control point, ensuring that the fraction of industrial output
allocated to industry (``fioai = 1 - fioaa - fioac - fioas``) remains
non-negative.

A first-order lag (τ = :data:`CONTROL_DELAY_TAU` years) is applied to the
interpolated control trajectories before they enter the World3 ODE, smoothing
abrupt step-changes between control points.

The calibrated baseline shows **time-varying** fioaa/fioac/fioas trajectories
computed endogenously by the standard World3 model.
"""

import os
import pickle

from gemseo import configure_logger
from gemseo import create_design_space
from gemseo import create_scenario
from gemseo.algos.pareto.utils import compute_pareto_optimal_points
from numpy import asarray as np_asarray
from numpy import ones as np_ones
from numpy import vstack as np_vstack
from numpy import linspace as np_linspace
from numpy import argmin as np_argmin
from numpy import abs as np_abs

from jax.numpy import stack

from matplotlib import pyplot as plt

# Reuse everything from the single-objective multi-variable module.
from world3_multi_opt_simulation import AllocationConstraintDiscipline
from world3_multi_opt_simulation import CONTROL_BOUNDS
from world3_multi_opt_simulation import CONTROL_DEFAULTS
from world3_multi_opt_simulation import CONTROL_VARS
from world3_multi_opt_simulation import SECTOR_KEY_OUTPUTS  # noqa: F401 (re-exported)
from world3_multi_opt_simulation import MultiSimulationDiscipline
from world3_multi_opt_simulation import WorldOptMulti
from world3_multi_opt_simulation import _plot_scenario_comparison
from world3_multi_opt_simulation import run_calibrated_comparison
from world3_multi_opt_simulation import extract_state_at_year
from world3_multi_opt_simulation import _TIME_CONTROL_POINTS_1900
from world3_multi_opt_simulation import _TIME_CONTROL_POINTS_2000

from gemseo_jax.jax_discipline import JAXDiscipline

from jax_sd.world3.world3 import constants
from jax_sd.world3.world3 import initial_state as initial_state_1900
from jax_sd.world3.world3 import tables


class ParetoObjectiveDiscipline(JAXDiscipline):
    """Thin wrapper that combines obj_hwi and obj_ef into a single 2-D vector.

    GEMSEO 6.x MNBI expects one vector-valued objective (``dim >= 2``).
    This discipline takes the two scalar objectives produced by
    :class:`MultiSimulationDiscipline` and stacks them into a single
    ``pareto_obj`` array of shape ``(2,)``.
    """

    def __init__(self):
        def _combine(input_data):
            pareto_obj = stack([input_data["obj_hwi"], input_data["obj_ef"]])
            return {"pareto_obj": pareto_obj}

        super().__init__(
            function=_combine,
            input_names=["obj_hwi", "obj_ef"],
            output_names=["pareto_obj"],
            default_inputs={"obj_hwi": 0.0, "obj_ef": 0.0},
        )

# ---------------------------------------------------------------------------
# Pareto scenario runner
# ---------------------------------------------------------------------------

def run_pareto_scenario(
    time_initial=2000.0,
    time_final=2100.0,
    time_step=1.0,
    n_sub_optim=11,
    sub_optim_max_iter=500,
    output_dir="./world3_pareto",
    cal_result=None,
    calibrated_constants_dict=None,
    initial_state=None,
):
    """Compute the Pareto front between maximised HWI and minimised EF.

    Uses GEMSEO's **mNBI** algorithm to solve ``n_sub_optim`` interior NBI
    sub-problems plus two anchor problems (pure HWI and pure EF), giving
    ``n_sub_optim + 2`` Pareto-optimal solutions in total.  Each sub-problem
    is solved with **SLSQP**.

    Parameters
    ----------
    time_initial : float
        Optimisation start year (default 2000.0).  The scenario begins from
        the calibrated model's state at this year.
    time_final : float
        Simulation end year.
    time_step : float
        Integration step size (years).
    n_sub_optim : int
        Number of *interior* NBI sub-problems.  Together with the two anchor
        solutions this gives ``n_sub_optim + 2`` Pareto points.
    sub_optim_max_iter : int
        Maximum iterations for each SLSQP sub-problem.
    output_dir : str
        Directory for saving results and figures.
    cal_result : dict or None
        Pre-computed calibrated comparison simulation (1900–2100) from
        :func:`run_calibrated_comparison`.  When provided, it is used to
        derive the initial state at *time_initial* (if *initial_state* is None)
        and as the comparison trajectory in the combined Pareto plots.
        When None and *time_initial* == 2000.0, a calibrated run is performed
        internally.
    calibrated_constants_dict : dict or None
        Calibrated World3 constants.  Used in static inputs for the
        optimisation model and (if *cal_result* is None) to produce the
        calibrated comparison trajectory.
    initial_state : dict or None
        Explicit initial state dict.  When None, the state is extracted from
        *cal_result* at *time_initial*.

    Returns
    -------
    list[dict]
        Ordered list of simulation result dicts for each Pareto point (sorted
        by increasing ``obj_hwi``, i.e. from best EF to best HWI).
    """
    configure_logger()

    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    # Build static inputs
    opt_constants = dict(constants)
    if calibrated_constants_dict is not None:
        for name, val in calibrated_constants_dict.items():
            if name in opt_constants:
                opt_constants[name] = val
    static_inputs = {}
    static_inputs.update(opt_constants)
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})

    # Determine initial state and control-point grid
    if time_initial == 1900.0:
        time_control_points = _TIME_CONTROL_POINTS_1900
        init_state = initial_state_1900
    elif time_initial == 2000.0:
        time_control_points = _TIME_CONTROL_POINTS_2000
        if initial_state is not None:
            init_state = initial_state
        else:
            if cal_result is None:
                cal_result = run_calibrated_comparison(
                    calibrated_constants_dict=calibrated_constants_dict,
                    time_final=time_final,
                    time_step=time_step,
                )
            init_state = extract_state_at_year(
                cal_result, 2000.0, WorldOptMulti().states, 1900.0, time_step
            )
    else:
        raise ValueError(f"No initial state available for time_initial={time_initial!r}")

    n_pts = time_control_points.size

    # ------------------------------------------------------------------
    # Disciplines
    # ------------------------------------------------------------------
    # The MultiSimulationDiscipline outputs both obj_hwi and obj_ef as
    # separate scalars.  GEMSEO 6.x MNBI expects a *single* vector-valued
    # objective, so we chain a thin combiner discipline that stacks the
    # two scalars into ``pareto_obj`` of shape (2,).
    sim_disc = MultiSimulationDiscipline(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state=init_state,
        static_inputs=static_inputs,
        time_control_points=time_control_points,
        objective="hwi",
    )
    sim_disc.add_differentiated_outputs(["obj_hwi", "obj_ef"])
    sim_disc.compile_jit(pre_run=False)

    pareto_disc = ParetoObjectiveDiscipline()
    pareto_disc.add_differentiated_outputs(["pareto_obj"])
    pareto_disc.compile_jit(pre_run=False)

    constraint_disc = AllocationConstraintDiscipline(n_pts)

    # ------------------------------------------------------------------
    # Design space
    # ------------------------------------------------------------------
    design_space = create_design_space()
    for var in CONTROL_VARS:
        lb, ub = CONTROL_BOUNDS[var]
        default_val = CONTROL_DEFAULTS[var]
        design_space.add_variable(
            f"{var}_control_points",
            lower_bound=lb * np_ones(n_pts),
            upper_bound=ub * np_ones(n_pts),
            value=default_val * np_ones(n_pts),
            size=n_pts,
        )

    # ------------------------------------------------------------------
    # Scenario
    # ------------------------------------------------------------------
    # Use MDF formulation with the vector-valued pareto_obj as the single
    # objective.  MNBI will decompose the 2-D objective internally.
    # The AllocationConstraintDiscipline enforces fioaa + fioac + fioas <= 1.0
    # at every control point (passed to each SLSQP sub-problem by MNBI).
    scenario = create_scenario(
        [sim_disc, pareto_disc, constraint_disc],
        formulation_name="MDF",
        objective_name="pareto_obj",
        design_space=design_space,
    )

    # Feasibility constraint: fioaa + fioac + fioas <= 1.0 at each control
    # point (ensures fioai = 1 - fioaa - fioac - fioas >= 0).
    scenario.add_constraint("allocation_constraint", constraint_type="ineq")

    # ------------------------------------------------------------------
    # Execute with mNBI + SLSQP
    # ------------------------------------------------------------------
    # The GEMSEO algorithm is registered as "MNBI" (all-caps).
    # GEMSEO's algorithm registry lookup is case-insensitive in most
    # versions, so "MNBI" and "mNBI" both resolve to the same class.
    # n_sub_optim      : number of interior Pareto points (anchor problems add 2)
    # sub_optim_algo   : SLSQP handles bound + nonlinear constraints natively
    # sub_optim_max_iter: iteration budget per NBI sub-problem
    scenario.execute(
        algo_name="MNBI",
        max_iter=sub_optim_max_iter * (n_sub_optim + 2),  # total iteration budget across all sub-problems
        n_sub_optim=n_sub_optim,
        sub_optim_algo="SLSQP",
        sub_optim_max_iter=sub_optim_max_iter,
    )

    # ------------------------------------------------------------------
    # Collect Pareto-optimal results
    # ------------------------------------------------------------------
    # Step 1: extract all (x_vect, pareto_obj) pairs from the database.
    problem = scenario.formulation.optimization_problem
    database = problem.database

    all_x = []
    all_obj = []
    for x_hash, data in database.items():
        x_vect = (
            x_hash.unwrap()
            if hasattr(x_hash, "unwrap")
            else x_hash.array if hasattr(x_hash, "array") else x_hash
        )
        pareto_val = data.get("pareto_obj", None)
        if pareto_val is None or len(pareto_val) < 2:
            continue
        all_x.append(x_vect)
        all_obj.append([float(pareto_val[0]), float(pareto_val[1])])

    if not all_obj:
        print("WARNING: No pareto_obj entries found in the database.")
        return []

    obj_array = np_vstack(all_obj)  # shape (N, 2)

    # Step 2: keep only Pareto-efficient points (non-dominated).
    is_pareto = compute_pareto_optimal_points(obj_array)
    pareto_x = [x for x, flag in zip(all_x, is_pareto) if flag]
    pareto_obj = obj_array[is_pareto]
    # Keep a copy of ALL Pareto-efficient objectives for the front plot.
    all_pareto_obj = pareto_obj.copy()

    print(f"Pareto-efficient points: {len(pareto_x)} / {len(all_x)} total evaluations")

    # Step 3: subsample to at most (n_sub_optim + 2) well-spaced points
    # along the obj_hwi axis so that re-evaluation stays fast.
    max_points = n_sub_optim + 2
    if len(pareto_x) > max_points:
        # Pick well-spaced points along the first objective axis
        hwi_vals = pareto_obj[:, 0]
        targets = np_linspace(hwi_vals.min(), hwi_vals.max(), max_points)
        selected_idx = []
        used = set()
        for t in targets:
            idx = int(np_argmin(np_abs(hwi_vals - t)))
            if idx not in used:
                selected_idx.append(idx)
                used.add(idx)
        pareto_x = [pareto_x[i] for i in selected_idx]
        pareto_obj = pareto_obj[selected_idx]

    # Step 4: re-evaluate sim_disc only for the selected Pareto points.
    pareto_results = []
    for x_vect, obj_vals in zip(pareto_x, pareto_obj):
        input_pt = {
            f"{var}_control_points": x_vect[i * n_pts: (i + 1) * n_pts]
            for i, var in enumerate(CONTROL_VARS)
        }
        result = sim_disc.simulation(input_pt)
        result["obj_hwi"] = float(obj_vals[0])
        result["obj_ef"] = float(obj_vals[1])
        pareto_results.append(result)

    # Sort by obj_hwi ascending (most negative = best HWI last; best EF first)
    pareto_results.sort(key=lambda r: float(r["obj_hwi"]))

    # ------------------------------------------------------------------
    # Save all results
    # ------------------------------------------------------------------
    years = list(range(int(time_initial), int(time_final) + 1))

    with open(os.path.join(output_dir, "pareto_data.pickle"), "wb") as f:
        pickle.dump(pareto_results, f)

    # Pareto front scatter plot — show ALL Pareto-efficient points
    _plot_pareto_front(pareto_results, output_dir, all_pareto_obj=all_pareto_obj)

    # Combined plot with all Pareto points on the same figures,
    # coloured with the 'cool' colormap (cyan → magenta).
    if pareto_results:
        n_pareto = len(pareto_results)
        cmap = plt.cm.cool
        results_dict = {}
        if cal_result is not None:
            results_dict["Calibrated"] = (cal_result, "black", "--")
        for i, pareto_result in enumerate(pareto_results):
            color = cmap(i / max(n_pareto - 1, 1))
            results_dict[f"Pareto {i + 1}"] = (pareto_result, color, "-")
        _plot_scenario_comparison(
            results_dict,
            years,
            output_dir,
            filename_prefix="pareto_all_points",
            title_prefix="All Pareto points",
        )

    # Allocation stackplots for Pareto points 1, 3, 5, 7 (indices 0, 2, 4, 6).
    _plot_allocation_stackplots(pareto_results, years, output_dir)

    return pareto_results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

# Labels and colours for the four industrial-output allocation sectors.
_ALLOC_SECTORS = [
    ("fioaa", "Agriculture",  "#4daf4a"),  # green
    ("fioac", "Consumption",  "#ff7f00"),  # orange
    ("fioas", "Services",     "#984ea3"),  # purple
    ("fioai", "Industry",     "#377eb8"),  # blue
]


def _plot_allocation_stackplots(
    pareto_results,
    years,
    output_dir,
    selected_indices=(0, 2, 4, 6),
):
    """Save two figures with stacked-area allocation plots for selected Pareto points.

    For each selected Pareto point the function creates one subplot showing
    how total industrial output is allocated among the four sectors:

    - **Agriculture** : ``io × fioaa``
    - **Consumption** : ``io × fioac``
    - **Services**    : ``io × fioas``
    - **Industry**    : ``io × fioai``

    Two output figures are produced:

    * ``pareto_allocation_absolute.pdf`` – absolute allocation in trillion
      USD/yr (``io × fioXX / 1e12``).
    * ``pareto_allocation_relative.pdf`` – fractional allocation
      (``fioXX`` values which sum to 1.0 by construction).

    Parameters
    ----------
    pareto_results : list[dict]
        Ordered list of simulation result dicts (sorted by ``obj_hwi``).
        Must contain keys ``io``, ``fioaa``, ``fioac``, ``fioas``, ``fioai``.
    years : list[int]
        Year axis (one entry per simulation timestep).
    output_dir : str
        Directory in which to save the figures.
    selected_indices : tuple[int, ...]
        Zero-based indices into *pareto_results* to include (default: Pareto
        points 1, 3, 5, 7 → indices 0, 2, 4, 6).
    """
    # Keep only indices that exist in the results list.
    valid = [i for i in selected_indices if i < len(pareto_results)]
    if not valid:
        return

    n_panels = len(valid)
    n_years = len(years)

    def _trim(arr):
        a = np_asarray(arr, dtype=float)
        if a.ndim >= 1 and a.shape[0] != n_years:
            return a[-n_years:]
        return a

    for mode in ("absolute", "relative"):
        fig, axes = plt.subplots(
            1, n_panels,
            figsize=(4 * n_panels, 4),
            sharey=True,
            squeeze=False,
        )
        axes_row = axes[0]

        for col, idx in enumerate(valid):
            ax = axes_row[col]
            r = pareto_results[idx]

            io_arr = _trim(r["io"])
            fracs = [_trim(r[key]) for key, _, _ in _ALLOC_SECTORS]
            labels = [lbl for _, lbl, _ in _ALLOC_SECTORS]
            colors = [col_hex for _, _, col_hex in _ALLOC_SECTORS]

            if mode == "absolute":
                stacks = [io_arr * f / 1e12 for f in fracs]
                ylabel = r"Industrial output ($10^{12}$ USD/yr)"
            else:
                stacks = fracs
                ylabel = "Fraction of industrial output"

            ax.stackplot(years, stacks, labels=labels, colors=colors, alpha=0.85)
            ax.set_title(f"Pareto {idx + 1}", fontsize=10)
            ax.set_xlabel("Year")
            if col == 0:
                ax.set_ylabel(ylabel)
            ax.set_xlim(years[0], years[-1])
            if mode == "relative":
                ax.set_ylim(0, 1)

        # Legend on the last panel only to avoid duplication.
        handles, lbls = axes_row[-1].get_legend_handles_labels()
        axes_row[-1].legend(handles, lbls, loc="upper left", fontsize=8)

        title = (
            "Industrial output allocation – absolute"
            if mode == "absolute"
            else "Industrial output allocation – relative"
        )
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fname = f"pareto_allocation_{mode}.pdf"
        fig.savefig(os.path.join(output_dir, fname))
        plt.close(fig)


def _plot_pareto_front(pareto_results, output_dir, all_pareto_obj=None):
    """Plot and save the EF–HWI Pareto front.

    Parameters
    ----------
    pareto_results : list[dict]
        List of simulation result dicts sorted by ``obj_hwi``
        (subsampled points that were re-evaluated).
    output_dir : str
        Directory in which to save the figure.
    all_pareto_obj : ndarray or None
        Full array of shape ``(N, 2)`` with ``[obj_hwi, obj_ef]`` for every
        Pareto-efficient point found in the database.  When provided, these
        are shown as a light scatter behind the highlighted subsampled points.
    """
    if not pareto_results and all_pareto_obj is None:
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    # Layer 1: all Pareto-efficient points (light scatter)
    if all_pareto_obj is not None and len(all_pareto_obj) > 0:
        all_hwi = -all_pareto_obj[:, 0]  # flip sign for intuitive axis
        all_ef = all_pareto_obj[:, 1]
        # Sort for a clean connected line
        sort_idx = all_hwi.argsort()
        ax.plot(
            all_hwi[sort_idx], all_ef[sort_idx],
            "-", color="plum", lw=1, alpha=0.6, label=f"All Pareto points ({len(all_hwi)})",
        )
        ax.scatter(
            all_hwi, all_ef,
            s=15, color="plum", alpha=0.6, zorder=2,
        )

    # Layer 2: subsampled (re-evaluated) points — larger connected markers
    if pareto_results:
        hwi_vals = [-float(r["obj_hwi"]) for r in pareto_results]
        ef_vals  = [float(r["obj_ef"])   for r in pareto_results]
        ax.plot(
            hwi_vals, ef_vals,
            "o-", color="purple", lw=2, ms=8, zorder=3,
            label=f"Selected points ({len(hwi_vals)})",
        )
        # Annotate each selected point with its index
        for i, (h, e) in enumerate(zip(hwi_vals, ef_vals)):
            ax.annotate(
                f" {i + 1}", (h, e),
                fontsize=8, color="purple", fontweight="bold",
                zorder=4,
            )

    ax.set_xlabel("Discounted HWI (higher = better)")
    ax.set_ylabel("Discounted EF (lower = better)")
    ax.set_title("Pareto front: Human Welfare Index vs Ecological Footprint")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "pareto_front.pdf"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(
    time_initial=2000.0,
    time_final=2100.0,
    time_step=1.0,
    n_sub_optim=5,
    sub_optim_max_iter=500,
    calibrated_constants_dict=None,
):
    """Run calibrated comparison simulation and Pareto front exploration.

    Workflow
    --------
    1. Run :func:`run_calibrated_comparison` from 1900 to *time_final* using
       *calibrated_constants_dict* (or nominal constants if None).
    2. Extract the World3 state at *time_initial* (year 2000 by default) from
       the calibrated simulation — this becomes the optimisation starting point.
    3. Run the Pareto front exploration (mNBI + SLSQP) from *time_initial*.

    Parameters
    ----------
    time_initial : float
        Optimisation start year (default 2000.0).
    time_final : float
        Simulation end year.
    time_step : float
        Integration step size (years).
    n_sub_optim : int
        Number of interior NBI sub-problems.
    sub_optim_max_iter : int
        Maximum SLSQP iterations per NBI sub-problem.
    calibrated_constants_dict : dict or None
        Calibrated World3 constants from :func:`world3_calibration.main`.
        When None, nominal (BAU) constants are used as the baseline.

    Returns
    -------
    tuple[list[dict], dict]
        ``(pareto_results, cal_result)``
    """
    configure_logger()

    print("=" * 60)
    print("Calibrated baseline simulation (1900 → " + str(int(time_final)) + ")")
    print("=" * 60)
    cal_result = run_calibrated_comparison(
        calibrated_constants_dict=calibrated_constants_dict,
        time_final=time_final,
        time_step=time_step,
    )
    print("Calibrated baseline simulation complete.")

    # Extract the state at time_initial for the optimisation starting point
    init_state = extract_state_at_year(
        cal_result, time_initial, WorldOptMulti().states, 1900.0, time_step
    )

    print()
    print("=" * 60)
    print("Pareto front: mNBI (HWI vs EF)")
    print("=" * 60)
    pareto_results = run_pareto_scenario(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        n_sub_optim=n_sub_optim,
        sub_optim_max_iter=sub_optim_max_iter,
        cal_result=cal_result,
        calibrated_constants_dict=calibrated_constants_dict,
        initial_state=init_state,
    )
    print(f"Pareto scenario complete: {len(pareto_results)} Pareto points found.")

    return pareto_results, cal_result


if __name__ == "__main__":
    main()
