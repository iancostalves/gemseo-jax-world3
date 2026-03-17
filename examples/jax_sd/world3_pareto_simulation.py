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

The discount weights use an annual discount rate of 3 % (same as the
single-objective scenarios in :mod:`world3_multi_opt_simulation`).

The exploration of the Pareto front uses GEMSEO's **mNBI** (modified Normal
Boundary Intersection) algorithm.  Each NBI sub-problem is solved with the
**SLSQP** method, which natively handles the bound and linear inequality
constraints present in the World3 control-variable problem.

Seven control variables drive the optimisation (piecewise-linear trajectories
with one value per decade):

Agriculture : falm, fiald, fioaa
Capital     : fioac, fioas
Population  : dcfs, fsafc

A first-order lag (τ = :data:`CONTROL_DELAY_TAU` years) is applied to the
interpolated control trajectories before they enter the World3 ODE, smoothing
abrupt step-changes between control points.
"""

import json
import os
import pickle

from gemseo import configure_logger
from gemseo import create_design_space
from gemseo import create_scenario
from numpy import array as np_array
from numpy import ones as np_ones

from matplotlib import pyplot as plt

# Reuse everything from the single-objective multi-variable module.
from world3_multi_opt_simulation import CONTROL_BOUNDS
from world3_multi_opt_simulation import CONTROL_DEFAULTS
from world3_multi_opt_simulation import CONTROL_VARS
from world3_multi_opt_simulation import SECTOR_KEY_OUTPUTS  # noqa: F401 (re-exported)
from world3_multi_opt_simulation import MultiSimulationDiscipline
from world3_multi_opt_simulation import _plot_scenario_comparison
from world3_multi_opt_simulation import plot_comparison
from world3_multi_opt_simulation import run_bau_simulation

from jax_sd.world3.world3 import constants
from jax_sd.world3.world3 import initial_state as initial_state_1900
from jax_sd.world3.world3 import tables

# ---------------------------------------------------------------------------
# Pareto scenario runner
# ---------------------------------------------------------------------------

def run_pareto_scenario(
    time_initial=1900.0,
    time_final=2100.0,
    time_step=1.0,
    n_sub_optim=11,
    sub_optim_max_iter=500,
    output_dir="./world3_pareto",
    bau_result=None,
):
    """Compute the Pareto front between maximised HWI and minimised EF.

    Uses GEMSEO's **mNBI** algorithm to solve ``n_sub_optim`` interior NBI
    sub-problems plus two anchor problems (pure HWI and pure EF), giving
    ``n_sub_optim + 2`` Pareto-optimal solutions in total.  Each sub-problem
    is solved with **SLSQP**.

    Parameters
    ----------
    time_initial : float
        Simulation start year (1900.0 or 2020.0).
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
    bau_result : dict or None
        Pre-computed BAU simulation result.  When provided, BAU curves are
        overlaid on the time-series comparison plots for each Pareto anchor.

    Returns
    -------
    list[dict]
        Ordered list of simulation result dicts for each Pareto point (sorted
        by increasing ``obj_hwi``, i.e. from best EF to best HWI).
    """
    configure_logger()

    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    static_inputs = {}
    static_inputs.update({name: value for name, value in constants.items()})
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})

    if time_initial == 1900.0:
        time_control_points = np_array([
            1900., 1910., 1920., 1930., 1940., 1950.,
            1960., 1970., 1980., 1990., 2000., 2010.,
            2020., 2030., 2040., 2050., 2060., 2070.,
            2080., 2090., 2100.,
        ])
        init_state = initial_state_1900
    elif time_initial == 2020.0:
        with open("initial_2020_dict.json") as f:
            init_state = json.load(f)
        time_control_points = np_array([
            2020., 2030., 2040., 2050., 2060., 2070., 2080., 2090., 2100.,
        ])
    else:
        raise ValueError(f"No initial state available for time_initial={time_initial!r}")

    n_pts = time_control_points.size

    # ------------------------------------------------------------------
    # Discipline
    # ------------------------------------------------------------------
    # The MultiSimulationDiscipline always outputs both obj_hwi and obj_ef.
    # For the Pareto scenario we set objective="hwi" to avoid GEMSEO
    # complaints about an undefined primary objective; the actual mNBI
    # formulation only uses obj_hwi and obj_ef.
    disc = MultiSimulationDiscipline(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state=init_state,
        static_inputs=static_inputs,
        time_control_points=time_control_points,
        objective="hwi",
    )
    disc.add_differentiated_outputs(["obj_hwi", "obj_ef"])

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
    # Use MDF formulation with obj_hwi as the primary objective.
    # The second objective (obj_ef) is added via add_objective so that
    # the mNBI algorithm can form the bi-objective Pareto problem.
    scenario = create_scenario(
        [disc],
        formulation_name="MDF",
        objective_name="obj_hwi",
        design_space=design_space,
    )
    scenario.add_objective("obj_ef")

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
        n_sub_optim=n_sub_optim,
        sub_optim_algo="SLSQP",
        sub_optim_max_iter=sub_optim_max_iter,
    )

    # ------------------------------------------------------------------
    # Collect Pareto-optimal results
    # ------------------------------------------------------------------
    problem = scenario.formulation.opt_problem
    database = problem.database

    pareto_results = []
    for x_vect in database.keys():
        data = database[x_vect]
        if "obj_hwi" not in data or "obj_ef" not in data:
            continue
        # Re-evaluate discipline at this design point to get full time series
        input_pt = {
            f"{var}_control_points": x_vect[
                i * n_pts: (i + 1) * n_pts
            ]
            for i, var in enumerate(CONTROL_VARS)
        }
        result = disc.simulation(input_pt)
        pareto_results.append(result)

    # Sort by obj_hwi ascending (leftmost = best EF, rightmost = best HWI)
    pareto_results.sort(key=lambda r: float(r["obj_hwi"]))

    # ------------------------------------------------------------------
    # Save all results
    # ------------------------------------------------------------------
    years = list(range(int(time_initial), int(time_final) + 1))

    with open(os.path.join(output_dir, "pareto_data.pickle"), "wb") as f:
        pickle.dump(pareto_results, f)

    # Pareto front scatter plot
    _plot_pareto_front(pareto_results, output_dir)

    # Time-series plots for the two anchor solutions (best HWI, best EF)
    if pareto_results:
        result_ef_anchor = pareto_results[0]   # min obj_ef  → best EF
        result_hwi_anchor = pareto_results[-1]  # min obj_hwi → best HWI

        # Per-anchor comparison with BAU
        for anchor_result, label, prefix, color in [
            (result_hwi_anchor, "HWI-optimal", "pareto_hwi_anchor", "green"),
            (result_ef_anchor,  "EF-optimal",  "pareto_ef_anchor",  "steelblue"),
        ]:
            rd = {label: (anchor_result, color, "-")}
            if bau_result is not None:
                rd = {"BAU": (bau_result, "black", "--"), **rd}
            _plot_scenario_comparison(
                rd,
                years,
                output_dir,
                filename_prefix=prefix,
                title_prefix=f"Pareto anchor: {label}",
            )

        # Three-way comparison (HWI-anchor, EF-anchor, BAU)
        if bau_result is not None:
            plot_comparison(result_hwi_anchor, result_ef_anchor, bau_result, years, output_dir)

    return pareto_results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_pareto_front(pareto_results, output_dir):
    """Plot and save the EF–HWI Pareto front.

    Parameters
    ----------
    pareto_results : list[dict]
        List of simulation result dicts sorted by ``obj_hwi``.
    output_dir : str
        Directory in which to save the figure.
    """
    if not pareto_results:
        return

    # Convert stored objectives back to intuitive direction
    # obj_hwi = -∑ discount·HWI  → positive discounted HWI = -obj_hwi
    # obj_ef  =  ∑ discount·EF   → remains positive
    hwi_vals = [-float(r["obj_hwi"]) for r in pareto_results]
    ef_vals  = [float(r["obj_ef"])   for r in pareto_results]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(hwi_vals, ef_vals, "o-", color="purple", lw=2, ms=6)
    ax.set_xlabel("Discounted HWI (higher = better)")
    ax.set_ylabel("Discounted EF (lower = better)")
    ax.set_title("Pareto front: Human Welfare Index vs Ecological Footprint")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "pareto_front.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(
    time_initial=1900.0,
    time_final=2100.0,
    time_step=1.0,
    n_sub_optim=11,
    sub_optim_max_iter=500,
):
    """Run BAU simulation and Pareto front exploration.

    Parameters
    ----------
    time_initial : float
        Simulation start year (1900.0 or 2020.0).
    time_final : float
        Simulation end year.
    time_step : float
        Integration step size (years).
    n_sub_optim : int
        Number of interior NBI sub-problems.
    sub_optim_max_iter : int
        Maximum SLSQP iterations per NBI sub-problem.

    Returns
    -------
    tuple[list[dict], dict]
        ``(pareto_results, bau_result)``
    """
    configure_logger()

    print("=" * 60)
    print("BAU simulation (default control values)")
    print("=" * 60)
    bau_result = run_bau_simulation(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
    )
    print("BAU simulation complete.")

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
        bau_result=bau_result,
    )
    print(f"Pareto scenario complete: {len(pareto_results)} Pareto points found.")

    return pareto_results, bau_result


if __name__ == "__main__":
    main()
