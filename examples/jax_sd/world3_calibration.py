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
#                   Francois Gallard
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Calibration of all World3 constants against historical data.

The entire simulation and error-measure workflow is wrapped in a :class:`JAXChain`
so that end-to-end gradients (w.r.t. constants) are computed automatically via
JAX's forward-mode automatic differentiation.

Calibration targets
-------------------
* **Population** (1960–2020): ``pop`` (total, persons), ``le`` (life expectancy, years).
  Source: ``calibration_data/Population/POP_WORLD_1960_2020.csv``.
* **Arable land** (1961–2020): ``al`` (hectares).
  Source: ``calibration_data/Agriculture/ali.csv``.

Normalization
-------------
Each variable is normalized by its calibration-data value at :data:`NORM_YEAR`
(year 2000), which is the most recent year for which **all** three data sources
are available.  Dividing by the same reference year ensures that variables with
very different orders of magnitude (e.g. ``pop`` ≈ 6 × 10⁹ vs. ``le`` ≈ 67)
contribute equally to the total squared-error objective.

Design variables
----------------
All 55 World3 constants, grouped as a single 1-D GEMSEO design variable
``constants``.  Bounds are set to ``[0.5 × nominal, 2 × nominal]`` for most
parameters; fraction-type constants (which must remain in ``(0, 1)``) are
further clipped to ``[0.01, 0.99]``.

Output plots
------------
After optimisation, :func:`plot_calibration_results` generates three figures
(one per calibrated variable) each comparing:

* **BAU** (blue dashed line) – nominal World3 constants, 1900–2100 simulation.
* **Calibrated** (green solid line) – optimised constants, same simulation.
* **Data** (red dots) – historical calibration data.

Figures are written to ``world3_calibration/`` as
``calibration_pop.png``, ``calibration_le.png``, and ``calibration_al.png``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.pyplot import close as plt_close
from matplotlib.pyplot import savefig as plt_savefig
from matplotlib.pyplot import subplots

from gemseo import configure_logger
from gemseo import create_design_space
from gemseo import create_scenario
from numpy import array as np_array

from jax import vmap
from jax.lax import scan
from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array
from jax.numpy import atleast_1d
from jax.numpy import atleast_2d
from jax.numpy import concatenate
from jax.numpy import empty
from jax.numpy import sum as jnp_sum
from jax.numpy import square

from gemseo_jax.auto_jax_discipline import AutoJAXDiscipline
from gemseo_jax.jax_chain import JAXChain
from gemseo_jax.jax_discipline import JAXDiscipline

from jax_sd.world3.world3 import World3
from jax_sd.world3.world3 import constants as world3_constants
from jax_sd.world3.world3 import initial_state as world3_initial_state
from jax_sd.world3.world3 import tables as world3_tables

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).parents[2]
_CALIB_DIR = _REPO_ROOT / "calibration_data"

# ---------------------------------------------------------------------------
# Ordered list of all World3 constant names (defines the constants vector)
# ---------------------------------------------------------------------------

#: Ordered list of constant names; the optimisation vector uses this ordering.
CONSTANT_NAMES: list[str] = list(world3_constants.keys())

# ---------------------------------------------------------------------------
# Reference year for error normalization
# ---------------------------------------------------------------------------

#: Year used to normalize every calibration variable.
#:
#: Year 2000 is chosen because all three data sources (population, life
#: expectancy, and arable land) have observations in that year, so a single
#: common reference avoids per-variable first-year offsets.
NORM_YEAR: int = 2000

# ---------------------------------------------------------------------------
# Mapping: constant name → corresponding initial-state variable name
# ---------------------------------------------------------------------------

#: Maps each constant that sets the initial value of a state variable.
_CONSTANT_TO_STATE: dict[str, str] = {
    "ali": "al",
    "pali": "pal",
    "uili": "uil",
    "lferti": "lfert",
    "ici": "ic",
    "sci": "sc",
    "ppoli": "ppol",
    "p1i": "p1",
    "p2i": "p2",
    "p3i": "p3",
    "p4i": "p4",
    "nri": "nr",
}

# ---------------------------------------------------------------------------
# Calibration data loading
# ---------------------------------------------------------------------------


def load_population_calibration() -> pd.DataFrame:
    """Load world population calibration data (1960–2020).

    Returns:
        DataFrame indexed by integer year with columns ``pop`` (total population,
        persons) and ``le`` (life expectancy, years).
    """
    path = _CALIB_DIR / "Population" / "POP_WORLD_1960_2020.csv"
    df = pd.read_csv(path, index_col=0)
    df.index = df["year"].astype(int)
    df.index.name = "year"
    df["pop"] = df["p1"] + df["p2"] + df["p3"] + df["p4"]
    return df[["pop", "life_expectancy"]].rename(columns={"life_expectancy": "le"})


def load_agriculture_calibration() -> pd.Series:
    """Load world arable-land calibration data (1961–2020).

    Source: ``calibration_data/Agriculture/ali.csv``.
    Raw unit: 1 000 ha per zone; converted to ha by multiplying by 1 000.

    Returns:
        Series indexed by integer year with values in hectares.
    """
    ali_df = pd.read_csv(_CALIB_DIR / "Agriculture" / "ali.csv")
    # CSV uses French column names from the original data source:
    # 'Année' = year, 'Valeur' = value (in 1000 ha per zone)
    al_world = ali_df.groupby("Année")["Valeur"].sum() * 1_000.0
    al_world.index = al_world.index.astype(int)
    al_world.index.name = "year"
    return al_world


# ---------------------------------------------------------------------------
# Calibration-error function (pure JAX – suitable for AutoJAXDiscipline)
# ---------------------------------------------------------------------------


def compute_calibration_error(
    pop_calib_sim,
    le_calib_sim,
    al_calib_sim,
    calib_pop,
    calib_le,
    calib_al,
    ref_pop,
    ref_le,
    ref_al,
):
    """Compute the normalised calibration error (sum of squared relative errors).

    Each variable is normalised by its calibration-data value at a reference
    year so that variables with different orders of magnitude contribute equally.

    Args:
        pop_calib_sim: Simulated total population at calibration years.
        le_calib_sim: Simulated life expectancy at calibration years.
        al_calib_sim: Simulated arable land at calibration years.
        calib_pop: Calibration population array (static).
        calib_le: Calibration life-expectancy array (static).
        calib_al: Calibration arable-land array (static).
        ref_pop: Reference population value for normalisation (static).
        ref_le: Reference life-expectancy value for normalisation (static).
        ref_al: Reference arable-land value for normalisation (static).

    Returns:
        Scalar total normalised calibration error.
    """
    pop_err = (pop_calib_sim - calib_pop) / ref_pop
    le_err = (le_calib_sim - calib_le) / ref_le
    al_err = (al_calib_sim - calib_al) / ref_al
    calibration_error = jnp_sum(square(pop_err)) + jnp_sum(square(le_err)) + jnp_sum(square(al_err))
    return calibration_error


# ---------------------------------------------------------------------------
# CalibrationSimDiscipline
# ---------------------------------------------------------------------------


class CalibrationSimDiscipline(JAXDiscipline):
    """JAXDiscipline that runs the World3 simulation with dynamic constants.

    All World3 constants are treated as **dynamic** inputs (not pre-compiled
    into the JAX computation graph), so JAX's automatic differentiation can
    compute gradients of any output with respect to any constant.

    Tables and delay objects remain **static** (they are Python objects, not
    JAX arrays, and they do not change between optimisation iterations).

    Inputs
    ------
    ``constants`` : 1-D JAX array of length ``len(CONSTANT_NAMES)``
        Ordered according to :data:`CONSTANT_NAMES`.

    Outputs
    -------
    ``pop_calib_sim``, ``le_calib_sim``, ``al_calib_sim`` : 1-D JAX arrays
        Simulated total population, life expectancy, and arable land,
        evaluated at the calibration years.
    """

    def __init__(
        self,
        time_initial: float,
        time_final: float,
        time_step: float,
        calib_years_pop: np.ndarray,
        calib_years_le: np.ndarray,
        calib_years_al: np.ndarray,
    ):
        """Initialise the discipline.

        Args:
            time_initial: Simulation start year (e.g. 1900).
            time_final: Simulation end year (e.g. 2100).
            time_step: Integration time step in years (e.g. 1.0).
            calib_years_pop: Integer years for population calibration comparison.
            calib_years_le: Integer years for life-expectancy calibration comparison.
            calib_years_al: Integer years for arable-land calibration comparison.
        """
        # ------------------------------------------------------------------
        # Build the World3 model with *tables only* as static inputs.
        # Constants are intentionally left out of static_inputs so that JAX
        # traces through them and computes gradients.
        # ------------------------------------------------------------------
        model = World3()
        static_inputs = {
            f"{name}_table": obj for name, obj in world3_tables.items()
        }
        model.make_output_chain(
            static_inputs=static_inputs, plot_coupling_graph=False
        )
        self._model = model

        # ------------------------------------------------------------------
        # Pre-compute time arrays (static – do not change per iteration)
        # ------------------------------------------------------------------
        time_array = append(arange(time_initial, time_final, time_step), time_final)
        # Use integer division (same as EulerSolver) to ensure all steps have
        # exactly time_step width; the actual step may differ slightly if
        # time_step does not evenly divide the range.
        n_steps = int((time_final - time_initial) // time_step)
        time_step_actual = (time_final - time_initial) / n_steps

        self._time_array = time_array
        self._time_step_val = float(time_step_actual)
        self._exo_array = empty((len(time_array), 1))  # BAU: no exogenous inputs

        # Pre-compute simulation indices for calibration years
        sim_years = np.round(np.array(time_array)).astype(int)
        self._idx_pop = self._years_to_indices(sim_years, calib_years_pop)
        self._idx_le = self._years_to_indices(sim_years, calib_years_le)
        self._idx_al = self._years_to_indices(sim_years, calib_years_al)

        # ------------------------------------------------------------------
        # Nominal constant values (used as default inputs)
        # ------------------------------------------------------------------
        nominal_constants = np_array(
            [world3_constants[name] for name in CONSTANT_NAMES], dtype=float
        )

        super().__init__(
            function=self._simulate,
            input_names=["constants"],
            output_names=["pop_calib_sim", "le_calib_sim", "al_calib_sim"],
            default_inputs={"constants": nominal_constants},
        )

    @staticmethod
    def _years_to_indices(sim_years: np.ndarray, calib_years: np.ndarray) -> np.ndarray:
        """Return simulation indices corresponding to calibration years."""
        return np.array(
            [int(np.where(sim_years == yr)[0][0]) for yr in calib_years]
        )

    def _compute_initial_state_concat(self, constants_dict: dict) -> "jax.Array":
        """Compute the concatenated initial-state vector from constants.

        Constants that define initial state values (e.g. ``ali`` → ``al``) are
        taken from *constants_dict* (JAX-traced).  All other initial states
        (pre-computed delay equilibria) are taken from the default
        :data:`world3_initial_state` as concrete values.
        """
        parts = []
        for s in self._model.states:
            if s in _CONSTANT_TO_STATE.values():
                # Find the constant that initialises this state
                const_name = next(
                    k for k, v in _CONSTANT_TO_STATE.items() if v == s
                )
                parts.append(atleast_1d(constants_dict[const_name]))
            else:
                # Use the pre-computed equilibrium value (concrete/static)
                parts.append(atleast_1d(array(world3_initial_state[s])))
        return concatenate(parts)

    def _simulate(self, input_data: dict) -> dict:
        """Run the World3 simulation and return outputs at calibration years.

        This method is the ``function`` argument to :class:`JAXDiscipline` and
        is traced by JAX for automatic differentiation.

        Args:
            input_data: Dict containing key ``"constants"`` (1-D JAX array).

        Returns:
            Dict with keys ``"pop_calib_sim"``, ``"le_calib_sim"``,
            ``"al_calib_sim"``.
        """
        constants_vector = input_data["constants"]
        # Unpack the vector into a dict; each value is a traced JAX scalar.
        constants_dict = {
            name: constants_vector[i]
            for i, name in enumerate(CONSTANT_NAMES)
        }

        initial_state_concat = self._compute_initial_state_concat(constants_dict)

        # ------------------------------------------------------------------
        # Right-hand side: state derivatives at a single timestep.
        # constants_dict is captured via closure – JAX traces through it.
        # ------------------------------------------------------------------
        def _rhs(time, state, exo):
            inp = {"time": time}
            for s in self._model.states:
                inp[s] = state[self._model.state_indexes[s]]
            inp.update(constants_dict)
            if self._model.exogenous:
                for i, e in enumerate(self._model.exogenous):
                    inp[e] = exo[i]
            values = self._model.chain.compute_all(inp)
            return concatenate(
                [atleast_1d(values[f"{s}_rate"]) for s in self._model.states]
            )

        # ------------------------------------------------------------------
        # Euler integration using jax.lax.scan (fully differentiable).
        # ------------------------------------------------------------------
        def _euler_step(state, timed_exo):
            t = timed_exo[0]
            exo_t = timed_exo[1:]
            state_rate = _rhs(t, state, exo_t)
            next_state = state + self._time_step_val * state_rate
            return next_state, next_state

        timed_exo = concatenate(
            [atleast_2d(self._time_array).T, self._exo_array], axis=1
        )
        _, all_states = scan(_euler_step, initial_state_concat, timed_exo)

        # ------------------------------------------------------------------
        # Re-compute outputs at every timestep via vmap.
        # ------------------------------------------------------------------
        def _compute_ts(time, state, exo):
            inp = {"time": time}
            for s in self._model.states:
                inp[s] = state[self._model.state_indexes[s]]
            inp.update(constants_dict)
            if self._model.exogenous:
                for i, e in enumerate(self._model.exogenous):
                    inp[e] = exo[i]
            values = self._model.chain.compute_all(inp)
            return {**inp, **values}

        results = vmap(_compute_ts)(
            self._time_array, all_states, self._exo_array
        )

        # ------------------------------------------------------------------
        # Extract outputs at calibration years.
        # ------------------------------------------------------------------
        pop_calib_sim = results["pop"][self._idx_pop]
        le_calib_sim = results["le"][self._idx_le]
        al_calib_sim = results["al"][self._idx_al]

        # Ensure 1-D outputs so Jacobians have shape (n_out, n_in), not (n_out, 1, n_in).
        pop_calib_sim = pop_calib_sim.reshape(-1)
        le_calib_sim = le_calib_sim.reshape(-1)
        al_calib_sim = al_calib_sim.reshape(-1)

        return {
            "pop_calib_sim": pop_calib_sim,
            "le_calib_sim": le_calib_sim,
            "al_calib_sim": al_calib_sim,
        }


# ---------------------------------------------------------------------------
# Design-space bounds helpers
# ---------------------------------------------------------------------------

# Constants whose values must remain in (0, 1) (true fractions by definition)
_FRACTION_CONSTANTS = {
    "lfh",      # land fraction harvested (0–1)
    "pl",       # production land fraction (0–1)
    "lfpf",     # labor force participation fraction (0–1)
    "frpm",     # fraction of resources as persistent materials (0–1)
    "imef",     # industrial materials emission factor (0–1)
    "fipm",     # fraction of inputs as persistent materials (0–1)
    "fioacc",   # fraction of industrial output allocated to consumption const (0–1)
}

def _compute_bounds(
    name: str, nominal: float
) -> tuple[float, float]:
    """Return (lower_bound, upper_bound) for a single constant.

    Strategy:

    * **Fraction constants** (values expected in (0, 1)): clipped to
      ``[0.01, 0.99]``, but nominal must remain within bounds.
    * **Positive constants**: ``[0.5 × nominal, 2 × nominal]``.
    * **Constants with zero nominal**: small symmetric range ``[−1, 1]``
      (unlikely in World3 but handled defensively).
    """
    if name in _FRACTION_CONSTANTS:
        # For fraction constants: allow ±50% variation within (0.01, 0.99)
        # but ensure nominal value is contained within the bounds
        lb = max(0.01, 0.5 * nominal)
        ub = min(0.99, 2.0 * nominal)

        # Ensure nominal is within bounds by expanding if necessary
        if nominal < lb:
            lb = nominal * 0.99  # shrink lower bound slightly
        if nominal > ub:
            ub = nominal * 1.01  # expand upper bound slightly

        # Final safety: ensure lb <= ub
        if lb > ub:
            lb, ub = ub, lb
        return lb, ub

    if nominal > 0.0:
        lb = 0.5 * nominal
        ub = 2.0 * nominal
        # Ensure nominal is within bounds
        if nominal < lb:
            lb = nominal * 0.99
        if nominal > ub:
            ub = nominal * 1.01
        return lb, ub

    if nominal < 0.0:
        lb = 2.0 * nominal
        ub = 0.5 * nominal
        # Ensure bounds are valid; swap if inverted
        if lb > ub:
            lb, ub = ub, lb
        # Ensure nominal is within bounds
        if nominal < lb:
            lb = nominal * 1.01
        if nominal > ub:
            ub = nominal * 0.99
        return lb, ub

    # nominal == 0: small neighbourhood
    return -1.0, 1.0


# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------


def run_bau_simulation(
    time_initial: float = 1900.0,
    time_final: float = 2100.0,
    time_step: float = 1.0,
) -> dict:
    """Run World3 with nominal (BAU) constants and return simulation results.

    Tables and constants are both set as static inputs so the JIT-compiled
    simulation is fast.

    Args:
        time_initial: Simulation start year.
        time_final: Simulation end year.
        time_step: Integration step in years.

    Returns:
        Dictionary of simulation results keyed by variable name.
    """
    model = World3()
    static_inputs = {name: value for name, value in world3_constants.items()}
    static_inputs.update({f"{name}_table": obj for name, obj in world3_tables.items()})
    model.make_output_chain(static_inputs=static_inputs, plot_coupling_graph=False)
    return model.run_simulation(
        time_initial, time_final, time_step, world3_initial_state
    )


def run_calibrated_simulation(
    calibrated_constants_dict: dict,
    time_initial: float = 1900.0,
    time_final: float = 2100.0,
    time_step: float = 1.0,
) -> dict:
    """Run World3 with calibrated constants and return simulation results.

    The calibrated initial state is derived from those constants that also
    serve as initial state values (e.g. ``ali`` → ``al``, ``p1i`` → ``p1``).
    All other initial-state entries (pre-computed delay equilibria) are taken
    from :data:`world3_initial_state` unchanged.

    Args:
        calibrated_constants_dict: Mapping ``{constant_name: value}`` for the
            optimised constants.  Must contain all keys in :data:`CONSTANT_NAMES`.
        time_initial: Simulation start year.
        time_final: Simulation end year.
        time_step: Integration step in years.

    Returns:
        Dictionary of simulation results keyed by variable name.
    """
    # Build the initial state: replace entries that are driven by constants.
    calibrated_initial_state = dict(world3_initial_state)
    for const_name, state_name in _CONSTANT_TO_STATE.items():
        if const_name in calibrated_constants_dict:
            calibrated_initial_state[state_name] = calibrated_constants_dict[const_name]

    model = World3()
    static_inputs = dict(calibrated_constants_dict)
    static_inputs.update({f"{name}_table": obj for name, obj in world3_tables.items()})
    model.make_output_chain(static_inputs=static_inputs, plot_coupling_graph=False)
    return model.run_simulation(
        time_initial, time_final, time_step, calibrated_initial_state
    )


# ---------------------------------------------------------------------------
# Calibration comparison plots
# ---------------------------------------------------------------------------


def _sim_values(results: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (time_array, values_array) for *key* from a results dict."""
    time = np.asarray(results["time"], dtype=float).reshape(-1)
    vals = np.asarray(results[key], dtype=float).reshape(-1)
    return time, vals


def plot_calibration_results(
    bau_results: dict,
    cal_results: dict,
    pop_df: pd.DataFrame,
    al_series: pd.Series,
    output_dir: str,
) -> None:
    """Generate three calibration-comparison figures.

    Each figure shows one calibrated variable over the historical period
    (1960–2020) with three traces:

    * **World3 BAU** (blue dashed) – nominal constants.
    * **Calibrated** (green solid) – optimised constants.
    * **Calibration data** (red dots) – historical observations.

    All simulated values are read directly from the results dictionaries
    without additional unit conversions.

    Figures saved to *output_dir*:

    * ``calibration_pop.png`` – total population (billion persons)
    * ``calibration_le.png``  – life expectancy at birth (years)
    * ``calibration_al.png``  – arable land (Gha)

    Args:
        bau_results: Simulation results from :func:`run_bau_simulation`.
        cal_results: Simulation results from :func:`run_calibrated_simulation`.
        pop_df: DataFrame returned by :func:`load_population_calibration`
            (columns ``pop``, ``le``; indexed by integer year).
        al_series: Series returned by :func:`load_agriculture_calibration`
            (ha; indexed by integer year).
        output_dir: Directory where figures are saved (created if absent).
    """
    os.makedirs(output_dir, exist_ok=True)

    # Restrict plot x-range to the historical calibration period.
    _XMIN, _XMAX = 1960, 2020

    # -----------------------------------------------------------------------
    # 1. Total population
    # -----------------------------------------------------------------------
    fig, ax = subplots(figsize=(8, 5))
    t_bau, pop_bau = _sim_values(bau_results, "pop")
    t_cal, pop_cal = _sim_values(cal_results, "pop")
    cal_years = np.array(pop_df.index.astype(int))

    ax.plot(t_bau, pop_bau / 1e9, color="steelblue", linestyle="--",
            linewidth=1.5, label="World3 BAU")
    ax.plot(t_cal, pop_cal / 1e9, color="mediumseagreen", linestyle="-",
            linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, pop_df["pop"].values / 1e9, "o", color="tomato",
            ms=4, label="Calibration data")
    ax.axvline(NORM_YEAR, color="grey", linestyle=":", linewidth=1,
               label=f"Normalisation year ({NORM_YEAR})")
    ax.set_xlim(_XMIN, _XMAX)
    ax.set_xlabel("Year")
    ax.set_ylabel("Total population (billion persons)")
    ax.set_title("Total population – BAU vs calibrated vs data")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _path = os.path.join(output_dir, "calibration_pop.png")
    plt_savefig(_path, dpi=150)
    plt_close(fig)
    print(f"  Saved: calibration_pop.png")

    # -----------------------------------------------------------------------
    # 2. Life expectancy
    # -----------------------------------------------------------------------
    fig, ax = subplots(figsize=(8, 5))
    t_bau, le_bau = _sim_values(bau_results, "le")
    t_cal, le_cal = _sim_values(cal_results, "le")

    ax.plot(t_bau, le_bau, color="steelblue", linestyle="--",
            linewidth=1.5, label="World3 BAU")
    ax.plot(t_cal, le_cal, color="mediumseagreen", linestyle="-",
            linewidth=1.5, label="Calibrated")
    ax.plot(cal_years, pop_df["le"].values, "o", color="tomato",
            ms=4, label="Calibration data")
    ax.axvline(NORM_YEAR, color="grey", linestyle=":", linewidth=1,
               label=f"Normalisation year ({NORM_YEAR})")
    ax.set_xlim(_XMIN, _XMAX)
    ax.set_xlabel("Year")
    ax.set_ylabel("Life expectancy at birth (years)")
    ax.set_title("Life expectancy – BAU vs calibrated vs data")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _path = os.path.join(output_dir, "calibration_le.png")
    plt_savefig(_path, dpi=150)
    plt_close(fig)
    print(f"  Saved: calibration_le.png")

    # -----------------------------------------------------------------------
    # 3. Arable land
    # -----------------------------------------------------------------------
    fig, ax = subplots(figsize=(8, 5))
    t_bau, al_bau = _sim_values(bau_results, "al")
    t_cal, al_cal = _sim_values(cal_results, "al")
    al_years = np.array(al_series.index.astype(int))
    al_mask = (al_years >= _XMIN) & (al_years <= _XMAX)

    ax.plot(t_bau, al_bau / 1e9, color="steelblue", linestyle="--",
            linewidth=1.5, label="World3 BAU")
    ax.plot(t_cal, al_cal / 1e9, color="mediumseagreen", linestyle="-",
            linewidth=1.5, label="Calibrated")
    ax.plot(al_years[al_mask], al_series.values[al_mask] / 1e9, "o", color="tomato",
            ms=4, label="Calibration data (ali.csv × 1 000)")
    ax.axvline(NORM_YEAR, color="grey", linestyle=":", linewidth=1,
               label=f"Normalisation year ({NORM_YEAR})")
    ax.set_xlim(_XMIN, _XMAX)
    ax.set_xlabel("Year")
    ax.set_ylabel("Arable land (Gha)")
    ax.set_title("Arable land – BAU vs calibrated vs data")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _path = os.path.join(output_dir, "calibration_al.png")
    plt_savefig(_path, dpi=150)
    plt_close(fig)
    print(f"  Saved: calibration_al.png")


# ---------------------------------------------------------------------------
# Main calibration routine
# ---------------------------------------------------------------------------


def main() -> dict:
    """Run the World3 constant calibration.

    Returns:
        Optimisation result dictionary from the GEMSEO scenario.
    """
    configure_logger()

    # -----------------------------------------------------------------------
    # Output directory
    # -----------------------------------------------------------------------
    out_dir = "./world3_calibration"
    os.makedirs(out_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Simulation parameters
    # -----------------------------------------------------------------------
    time_initial = 1900.0
    time_final = 2100.0
    time_step = 1.0

    # -----------------------------------------------------------------------
    # Load calibration data
    # -----------------------------------------------------------------------
    pop_df = load_population_calibration()
    al_series = load_agriculture_calibration()

    # Common calibration years
    sim_years_set = set(
        range(int(time_initial), int(time_final) + 1)
    )

    pop_years = np.array(
        sorted(y for y in pop_df.index if y in sim_years_set)
    )
    le_years = pop_years  # same source as pop
    al_years = np.array(
        sorted(y for y in al_series.index if y in sim_years_set)
    )

    calib_pop = np_array(pop_df.loc[pop_years, "pop"].values, dtype=float)
    calib_le = np_array(pop_df.loc[le_years, "le"].values, dtype=float)
    calib_al = np_array(al_series.reindex(al_years).values, dtype=float)

    # Reference values: calibration data at NORM_YEAR (year 2000), which is the
    # most recent year for which all three data sources have observations.
    if NORM_YEAR not in pop_df.index:
        raise ValueError(
            f"NORM_YEAR={NORM_YEAR} is missing from the population calibration "
            f"data (available: {pop_df.index.min()}–{pop_df.index.max()})."
        )
    if NORM_YEAR not in al_series.index:
        raise ValueError(
            f"NORM_YEAR={NORM_YEAR} is missing from the agriculture calibration "
            f"data (available: {al_series.index.min()}–{al_series.index.max()})."
        )
    ref_pop = float(pop_df.loc[NORM_YEAR, "pop"])
    ref_le = float(pop_df.loc[NORM_YEAR, "le"])
    ref_al = float(al_series.loc[NORM_YEAR])

    # -----------------------------------------------------------------------
    # Build the two-discipline JAXChain:
    #
    #   CalibrationSimDiscipline   ──►  AutoJAXDiscipline(compute_calibration_error)
    #   (constants) → (pop, le, al)   (pop, le, al) → (calibration_error)
    # -----------------------------------------------------------------------

    # Discipline 1: World3 simulation with dynamic constants
    sim_disc = CalibrationSimDiscipline(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        calib_years_pop=pop_years,
        calib_years_le=le_years,
        calib_years_al=al_years,
    )

    # Discipline 2: normalised calibration error (pure JAX function)
    error_disc = AutoJAXDiscipline(
        compute_calibration_error,
        static_args={
            "calib_pop": array(calib_pop),
            "calib_le": array(calib_le),
            "calib_al": array(calib_al),
            "ref_pop": ref_pop,
            "ref_le": ref_le,
            "ref_al": ref_al,
        },
        name="calibration_error",
    )

    # JAXChain wraps the full simulation + error workflow
    calibration_chain = JAXChain([sim_disc, error_disc])
    calibration_chain.add_differentiated_outputs(["calibration_error"])
    calibration_chain.compile_jit(pre_run=False)

    # -----------------------------------------------------------------------
    # Design space: all World3 constants as a single 1-D variable
    # -----------------------------------------------------------------------
    nominal_values = np_array(
        [world3_constants[name] for name in CONSTANT_NAMES], dtype=float
    )
    lower_bounds = np.empty(len(CONSTANT_NAMES))
    upper_bounds = np.empty(len(CONSTANT_NAMES))
    for i, name in enumerate(CONSTANT_NAMES):
        lb, ub = _compute_bounds(name, float(world3_constants[name]))
        lower_bounds[i] = lb
        upper_bounds[i] = ub

    # Debug: check for invalid bounds
    for i, name in enumerate(CONSTANT_NAMES):
        if lower_bounds[i] > upper_bounds[i]:
            print(f"WARNING: Invalid bounds for {name}: "
                  f"nominal={float(world3_constants[name]):.6g}, "
                  f"lower={lower_bounds[i]:.6g}, upper={upper_bounds[i]:.6g}")

    design_space = create_design_space()
    design_space.add_variable(
        "constants",
        lower_bound=lower_bounds,
        upper_bound=upper_bounds,
        value=nominal_values,
        size=len(CONSTANT_NAMES),
    )

    # -----------------------------------------------------------------------
    # GEMSEO scenario
    # -----------------------------------------------------------------------
    scenario = create_scenario(
        [calibration_chain],
        objective_name="calibration_error",
        formulation_name="MDF",
        design_space=design_space,
        # grammar_type=calibration_chain.grammar_type,
    )
    scenario.execute(
        algo_name="L-BFGS-B",
        max_iter=1000,
        xtol_rel=1e-4,
        ftol_rel=1e-6,
    )

    # -----------------------------------------------------------------------
    # Report results
    # -----------------------------------------------------------------------
    opt_constants = design_space.get_current_value(["constants"])
    print("\nCalibrated constants:")
    for i, name in enumerate(CONSTANT_NAMES):
        nominal = world3_constants[name]
        calibrated = float(opt_constants[i])
        print(f"  {name:12s}  nominal={nominal:.4g}  calibrated={calibrated:.4g}")

    # -----------------------------------------------------------------------
    # Post-optimisation: run BAU and calibrated simulations, then plot
    # -----------------------------------------------------------------------
    calibrated_constants_dict = {
        name: float(opt_constants[i]) for i, name in enumerate(CONSTANT_NAMES)
    }

    print("\nRunning BAU simulation for comparison plots...")
    bau_results = run_bau_simulation(time_initial, time_final, time_step)

    print("Running calibrated simulation for comparison plots...")
    cal_results = run_calibrated_simulation(
        calibrated_constants_dict, time_initial, time_final, time_step
    )

    print(f"Generating calibration comparison plots in '{out_dir}/'...")
    plot_calibration_results(
        bau_results=bau_results,
        cal_results=cal_results,
        pop_df=pop_df,
        al_series=al_series,
        output_dir=out_dir,
    )

    return {
        "calibrated_constants": opt_constants,
        "constant_names": CONSTANT_NAMES,
    }


if __name__ == "__main__":
    result = main()
