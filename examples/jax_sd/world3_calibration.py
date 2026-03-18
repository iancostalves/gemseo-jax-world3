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

Non-target variables
--------------------
* **Nonrenewable resource fraction** (``nrfr``): intentionally **excluded** from
  the calibration objective.  Since the mid-1970s, continued exploration has
  outpaced consumption: world oil proved reserves grew from ~9.3 × 10¹⁰ t in
  1980 to ~2.4 × 10¹¹ t in 2020 (a factor of ~2.5×), opposite to the
  monotonically decreasing ``nrfr`` predicted by the World3 model.  Fitting the
  model's ``nrfr`` to this data would artificially inflate the optimizer's
  resource-depletion parameters.  Instead, the initial nonrenewable resource
  stock ``nri`` is **fixed** (not optimized) to a value derived from the latest
  proved reserves data (see :func:`load_nr_initial_from_data`).
  The resource sector is still **shown in plots** for visual comparison; only
  the calibration *objective* excludes it.

Initial nonrenewable resource stock
------------------------------------
``nri`` (the constant that sets ``nr(t=1900) = nri``) is fixed by
:func:`load_nr_initial_from_data` and **removed from the optimizer**.  The
function scales the nominal World3 value (1 × 10¹²) by the ratio of world
proved oil reserves in the latest available year (2020) to the 1980 reference
level, producing an updated estimate consistent with modern resource databases.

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
further clipped to ``[0.01, 0.99]``.  The ``nri`` constant is **fixed** (both
bounds equal to :func:`load_nr_initial_from_data`); the optimizer leaves it
unchanged.

Output plots
------------
After optimisation, :func:`plot_calibration_results` generates **five sector
figures** — one per World3 sector — each comparing:

* **BAU** (blue solid line) – nominal World3 constants, 1900–2100 simulation.
* **Calibrated** (green dashed line) – optimised constants, same simulation.
* **Data** (red dots) – historical calibration data.

The layout of each figure mirrors :mod:`calibration_comparison` (same subplots
and data sources), extended with the calibrated-scenario trace.

Figures are written to ``world3_calibration/``:
``population_sector.pdf``, ``agriculture_sector.pdf``, ``pollution_sector.pdf``,
``resource_sector.pdf``, and ``capital_sector.pdf``.
"""
from __future__ import annotations

import os
import sys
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
# Make calibration_comparison importable (same directory as this script).
# This gives access to: full-featured data loaders, _sim_interp, _calib_years,
# and the per-sector plot functions.
# ---------------------------------------------------------------------------
_EXAMPLES_JAX_SD = str(Path(__file__).parent)
if _EXAMPLES_JAX_SD not in sys.path:
    sys.path.insert(0, _EXAMPLES_JAX_SD)

import calibration_comparison as _cc  # noqa: E402  (import after sys.path update)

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

def load_nr_initial_from_data() -> float:
    """Estimate the initial nonrenewable resource stock (``nri``) from proved reserves.

    The nominal World3 value ``nri = 1 × 10¹²`` resource units was calibrated
    for year 1900 (Meadows et al., 1972/1974) and represents an estimate of all
    non-renewable resources available at that time.  Since then, continued
    exploration has increased proved reserves substantially.  This function
    derives an updated ``nri`` that reflects modern data.

    **Method** — oil proved reserves as a proxy for all NRR:

    * Oil proved reserves are the only non-renewable resource with a complete
      time series starting in 1980 (the earliest year in the dataset).  Coal
      reserves data is available only for 2020, so a time-series ratio cannot
      be computed for coal.
    * The function scales the nominal ``nri`` by the ratio of world oil proved
      reserves in the *latest available year* (2020) to the 1980 reference
      level (the earliest year in the dataset, close to the original World3
      calibration period):

      .. math::

         \\text{nri\\_from\\_data} = \\text{nri\\_nominal}
         \\times \\frac{\\text{oil\\_reserves}_{\\text{latest}}}{
                        \\text{oil\\_reserves}_{1980}}

    * Using 1980 as the baseline is motivated by its proximity to the original
      World3 calibration studies and by it being the first year for which
      global oil reserve statistics are available.

    **Rationale for fixing** ``nri``:

    World proved oil reserves grew from ~9.3 × 10¹⁰ t in 1980 to
    ~2.4 × 10¹¹ t in 2020 (factor ≈ 2.5×) because exploration outpaced
    consumption.  This trend contradicts the model's monotonically decreasing
    ``nrfr = nr / nri``.  Letting the optimizer freely vary ``nri`` would
    therefore drive it toward physically meaningless values that simply make
    ``nrfr`` decrease slowly enough to fit the data.  Fixing ``nri`` to the
    latest data-derived estimate removes this degree of freedom and keeps the
    model's resource dynamics consistent with observed reserves.

    Returns:
        float: Updated ``nri`` value in World3 resource units.

    Raises:
        FileNotFoundError: If the oil proved reserves CSV is not found.
        ValueError: If no ``'World'`` entity is present in the data.
    """
    oil_res_path = _CALIB_DIR / "Ressource" / "Oil" / "Oil proved reserves.csv"
    oil_df = pd.read_csv(oil_res_path)
    world_mask = oil_df["Entity"] == "World"
    if not world_mask.any():
        raise ValueError(
            f"No 'World' entity found in {oil_res_path}. "
            "Cannot compute NRI from data."
        )
    oil_res = oil_df[world_mask].set_index("Year")["Oil proved reserves - t"]
    oil_res.index = oil_res.index.astype(int)
    oil_res = oil_res.sort_index()

    ref_year = int(oil_res.index.min())   # first year of data (1980)
    ref_val = float(oil_res.iloc[0])      # proved reserves at ref_year
    latest_val = float(oil_res.iloc[-1])  # proved reserves at latest year

    nri_nominal = float(world3_constants["nri"])  # 1e12 resource units
    scaling = latest_val / ref_val
    return nri_nominal * scaling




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

    **Calibration targets**: population (``pop``), life expectancy (``le``),
    and arable land (``al``).

    **Excluded from objective**: ``nrfr`` (nonrenewable resource fraction
    remaining).  Global proved reserves have *increased* since the 1970s due
    to new discoveries outpacing consumption, which is the opposite of the
    model's monotonically decreasing ``nrfr``.  Including ``nrfr`` in the
    objective would create a misleading calibration signal.  The resource
    sector is visualised separately for context; only the objective excludes it.
    The initial resource stock ``nri`` is fixed externally via
    :func:`load_nr_initial_from_data` rather than being optimised.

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
# Calibration comparison plots (sector-level, one figure per sector)
# ---------------------------------------------------------------------------
# Root cause of "zero-valued plots" in earlier code versions
# ------------------------------------------------------------------
# Before the ``reshape(-1)`` fix was applied to ``_simulate``, the outputs
# ``pop_calib_sim``, ``le_calib_sim``, and ``al_calib_sim`` had shape
# ``(n_years, 1)`` instead of ``(n_years,)``.  The resulting Jacobians
# passed to L-BFGS-B had shape ``(1, n_years, 1, n_constants)`` instead of
# the expected ``(1, n_years, n_constants)``, causing the optimiser to
# receive incorrect gradient information and converge to a near-zero
# (degenerate) solution.  The plots then showed the *calibrated* scenario
# at essentially zero while the BAU line remained correct.
#
# The fix (``pop_calib_sim = pop_calib_sim.reshape(-1)`` etc.) was applied
# in the ``_simulate`` method of ``CalibrationSimDiscipline``.
# ------------------------------------------------------------------


def plot_calibration_results(
    bau_results: dict,
    cal_results: dict,
    output_dir: str,
) -> None:
    """Generate per-sector calibration-comparison figures (one figure per sector).

    Each figure mirrors the layout produced by :mod:`calibration_comparison`
    but adds a green dashed **Calibrated** trace alongside the blue **BAU**
    trace and the red data dots.

    Five figures are written to *output_dir*:

    * ``population_sector.pdf`` – pop, le, cbr, cdr, tf, b (2 × 3 subplots)
    * ``agriculture_sector.pdf`` – al, pal, uil, lfc (2 × 2 subplots)
    * ``pollution_sector.pdf``  – ppolx, ppgio, ppgao, ppasr (2 × 2 subplots)
    * ``resource_sector.pdf``   – nrfr, nrur, coal energy, oil energy (2 × 2 subplots)
    * ``capital_sector.pdf``    – ic, sc, iopc, lf (2 × 2 subplots)

    The data loaders, interpolation helpers, and individual sector-plot
    functions are imported from :mod:`calibration_comparison` to avoid
    code duplication.

    Args:
        bau_results: Simulation results from :func:`run_bau_simulation`.
        cal_results: Simulation results from :func:`run_calibrated_simulation`.
        output_dir: Directory where figures are saved (created if absent).
    """
    os.makedirs(output_dir, exist_ok=True)

    print("Loading calibration data for sector plots...")
    pop_calib_full = _cc.load_population_calibration()
    agr_calib_full = _cc.load_agriculture_calibration()
    pol_calib = _cc.load_pollution_calibration()
    res_calib = _cc.load_resource_calibration()
    cap_calib = _cc.load_capital_calibration()
    print("  Calibration data loaded.")

    _cc.plot_population_sector(bau_results, pop_calib_full, output_dir,
                               cal_results=cal_results)
    _cc.plot_agriculture_sector(bau_results, agr_calib_full, output_dir,
                                cal_results=cal_results)
    _cc.plot_pollution_sector(bau_results, pol_calib, output_dir,
                              cal_results=cal_results)
    _cc.plot_resource_sector(bau_results, res_calib, output_dir,
                             cal_results=cal_results)
    _cc.plot_capital_sector(bau_results, cap_calib, output_dir,
                            cal_results=cal_results)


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
    # Initial nonrenewable resource stock: fixed from data, not optimised.
    #
    # World proved oil reserves have grown ~2.5× from 1980 to 2020 (new
    # discoveries outpacing consumption), contradicting the model's
    # monotonically decreasing nrfr.  Letting the optimizer freely change
    # nri would create a misleading calibration result.  Instead nri is
    # fixed to a value derived from the latest proved reserves data via
    # load_nr_initial_from_data(), which scales the nominal World3 estimate
    # by the ratio of current (2020) to 1980 oil proved reserves.
    # -----------------------------------------------------------------------
    nri_from_data = load_nr_initial_from_data()
    print(
        f"NRI fixed from data: {nri_from_data:.4e} "
        f"(nominal={world3_constants['nri']:.4e}, "
        f"scaling={nri_from_data / world3_constants['nri']:.4f}×)"
    )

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

    # Fix nri to the data-derived value: set lb == ub == value so the
    # optimizer cannot move it.  This enforces nr(t=1900) = nri_from_data.
    _nri_idx = CONSTANT_NAMES.index("nri")
    lower_bounds[_nri_idx] = nri_from_data
    upper_bounds[_nri_idx] = nri_from_data
    nominal_values[_nri_idx] = nri_from_data

    # Debug: check for invalid bounds (should not occur after nri fix)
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
        output_dir=out_dir,
    )

    return {
        "calibrated_constants": opt_constants,
        "constant_names": CONSTANT_NAMES,
    }


if __name__ == "__main__":
    result = main()
