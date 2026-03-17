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
Each variable is normalized by its calibration-data value at a fixed reference
year (1960 for population/le, 1961 for al) so that variables with very different
orders of magnitude contribute equally to the total error.

Design variables
----------------
All 55 World3 constants, grouped as a single 1-D GEMSEO design variable
``constants``.  Bounds are set to ``[0.5 × nominal, 2 × nominal]`` for most
parameters; fraction-type constants (which must remain in ``(0, 1)``) are
further clipped to ``[0.01, 0.99]``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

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
    return jnp_sum(square(pop_err)) + jnp_sum(square(le_err)) + jnp_sum(square(al_err))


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
      ``[0.01, 0.99]``.
    * **Positive constants**: ``[0.5 × nominal, 2 × nominal]``.
    * **Constants with zero nominal**: small symmetric range ``[−1, 1]``
      (unlikely in World3 but handled defensively).
    """
    if name in _FRACTION_CONSTANTS:
        lb = max(0.01, 0.5 * nominal)
        ub = min(0.99, 2.0 * nominal)
        return lb, ub

    if nominal > 0.0:
        return 0.5 * nominal, 2.0 * nominal

    if nominal < 0.0:
        return 2.0 * nominal, 0.5 * nominal  # both negative

    # nominal == 0: small neighbourhood
    return -1.0, 1.0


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

    # Reference values: calibration data at the first available year
    ref_pop = float(calib_pop[0])  # value at 1960
    ref_le = float(calib_le[0])    # value at 1960
    ref_al = float(calib_al[0])    # value at 1961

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

    design_space = create_design_space()
    design_space.add_variable(
        "constants",
        l_b=lower_bounds,
        u_b=upper_bounds,
        value=nominal_values,
        size=len(CONSTANT_NAMES),
    )

    # -----------------------------------------------------------------------
    # GEMSEO scenario
    # -----------------------------------------------------------------------
    scenario = create_scenario(
        [calibration_chain],
        "MDF",
        "calibration_error",
        design_space,
        grammar_type=calibration_chain.grammar_type,
    )
    scenario.execute({
        "max_iter": 100,
        "algo": "L-BFGS-B",
        "algo_options": {"xtol_rel": 1e-4, "ftol_rel": 1e-6},
    })

    # -----------------------------------------------------------------------
    # Report results
    # -----------------------------------------------------------------------
    opt_constants = design_space.get_current_value(["constants"])
    print("\nCalibrated constants:")
    for i, name in enumerate(CONSTANT_NAMES):
        nominal = world3_constants[name]
        calibrated = float(opt_constants[i])
        print(f"  {name:12s}  nominal={nominal:.4g}  calibrated={calibrated:.4g}")

    return {
        "calibrated_constants": opt_constants,
        "constant_names": CONSTANT_NAMES,
    }


if __name__ == "__main__":
    result = main()
