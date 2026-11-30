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
"""World3 multi-variable optimization scenarios.

Two optimization-based scenarios on World3 using cumulative time-discounted
objectives:

- Maximize cumulative time-discounted Human Welfare Index (HWI)
- Minimize cumulative time-discounted Ecological Footprint (EF)

Optimization variables (industrial-output allocation fractions only):

Agriculture:
  - fioaa : fraction of industrial output allocated to agriculture  [0, 0.4]

Capital:
  - fioac : fraction of industrial output allocated to consumption  [0.1, 0.9]
  - fioas : fraction of industrial output allocated to services  [0, 0.3]

All other World3 control variables (falm, fiald, dcfs, fsafc) remain
computed endogenously by the model equations so that the calibrated
baseline and the optimization scenarios both show realistic, time-varying
trajectories for these variables.

Feasibility constraint (SLSQP):
  fioaa + fioac + fioas <= 1.0  at every control point, ensuring
  fioai = 1 - fioaa - fioac - fioas >= 0 (non-negative industry allocation).
"""

import json
import os
import pickle
import sys
from pathlib import Path

from gemseo import configure_logger
from gemseo import create_design_space
from gemseo import create_scenario
from numpy import array as np_array
from numpy import ones as np_ones
from numpy import linspace
from numpy import asarray as np_asarray
from numpy import argmin as np_argmin
from numpy import abs as np_abs

# Make world3_calibration importable when this module is imported directly
# (both scripts live in the same examples/jax_sd/ directory).
_EXAMPLES_DIR = str(Path(__file__).parent)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

import _optim_utils as _ou  # noqa: E402

from jax import jit
from jax import vmap
from jax.lax import scan as jax_scan
from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array
from jax.numpy import atleast_1d
from jax.numpy import concatenate
from jax.numpy import interp
from jax.numpy import log
from jax.numpy import maximum
from jax.numpy import minimum
from jax.numpy import power
from jax.numpy import sum as jnp_sum

from matplotlib import pyplot as plt

from gemseo_jax.jax_discipline import JAXDiscipline
from jax_sd.euler import EulerSolver
from jax_sd.system_dynamics_model import SystemDynamicsModel
from jax_sd.table_function import TableFunction

from jax_sd.system_dynamics_model import merge_systems

from jax_sd.world3.agriculture import Agriculture
from jax_sd.world3.capital import Capital
from jax_sd.world3.pollution import Pollution
from jax_sd.world3.population import Population
from jax_sd.world3.resource import Resource

from jax_sd.world3.world3 import constants
from jax_sd.world3.world3 import initial_state as initial_state_1900
from jax_sd.world3.world3 import tables

# ---------------------------------------------------------------------------
# Tabulated functions for ecological footprint and human welfare index
# (same as in world3_opt_simulation.py)
# ---------------------------------------------------------------------------

table_lei = TableFunction(
    input_data=array([25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0]),
    output_data=array([0.0, 0.16, 0.33, 0.5, 0.67, 0.84, 1.0]),
    input_name="le",
    output_name="lei",
)

table_ei = TableFunction(
    input_data=array([0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0]),
    output_data=array([0.0, 0.81, 0.88, 0.92, 0.95, 0.98, 0.99, 1.0]),
    input_name="gdpc",
    output_name="ei",
)

table_gdpc = TableFunction(
    input_data=array([0.0, 200.0, 400.0, 600.0, 800.0, 1000.0]),
    output_data=array([120.0, 600.0, 1200.0, 1800.0, 2500.0, 3200.0]),
    input_name="iopc",
    output_name="gdpc",
)

table_al = TableFunction(
    input_data=linspace(1900, 2100, 11),
    output_data=array([9., 10., 11., 13., 16., 20., 24., 26., 27., 27., 27.]) * 1e8,
    input_name="time",
    output_name="al",
)

tables.update({
    "lei": table_lei,
    "ei": table_ei,
    "gdpc": table_gdpc,
    "al": table_al,
})

constants.update({
    "ghup": 4e-9,
    "uil": 8.2e6,
})

# ---------------------------------------------------------------------------
# Ordered list of the 3 optimization variables (industrial-output allocation
# fractions).  All other variables (falm, fiald, dcfs, fsafc) remain
# computed endogenously by the World3 equations.
# The order determines which column of the exogenous array each variable
# occupies in the Euler solver.
# ---------------------------------------------------------------------------
CONTROL_VARS = ["fioaa", "fioac", "fioas"]

# Default (baseline) values for each control variable at each control point.
CONTROL_DEFAULTS = {
    "fioaa": 0.1,    # fraction IO → agriculture (typical: 0–0.4)
    "fioac": 0.43,   # fraction IO → consumption (typical: 0.3–0.83)
    "fioas": 0.1,    # fraction IO → services (typical: 0–0.3)
}

# Bounds for each control variable
CONTROL_BOUNDS = {
    "fioaa": (0.0,  0.4),   # table range: fpc/ifpc ∈ [0,2.5] → fioaa ∈ [0,0.4]
    "fioac": (0.1,  0.9),   # extended from fioacv table range [0.3,0.83]
    "fioas": (0.0,  0.3),   # table range: sopc/isopc ∈ [0,2] → fioas ∈ [0,0.3]
}

# Annual discount rate for time-discounted objectives
DISCOUNT_RATE = 0.02

# Convergence tolerances shared by every policy-optimisation run (HWI optimum,
# EF optimum, and the mNBI Pareto sub-problems), so their iteration counts are
# directly comparable.  These may differ from the calibration tolerances.
POLICY_FTOL_REL = 1e-6
POLICY_XTOL_REL = 1e-6

# Time constant (years) for the first-order lag applied to each control
# variable after linear interpolation.  The lag smooths rapid changes in
# the piecewise-linear control trajectories before they reach the World3
# model, preventing numerical artefacts in the ODE integration.
CONTROL_DELAY_TAU = 25.0

# One representative output per World3 sector used in comparison plots.
# Format: (variable_name, y-axis label, sector name)
SECTOR_KEY_OUTPUTS = [
    ("fpc",  "Food per capita (kg/yr)",                  "Agriculture"),
    ("iopc", "Industrial output per capita (USD/yr)",    "Capital"),
    ("ppolx", "Persistent pollution index",              "Pollution"),
    ("pop",  "Total population",                         "Population"),
    ("le",   "life expectancy (yrs)",                    "Population"),
    ("nrfr", "Nonrenewable resource fraction remaining", "Resource"),
]


# ---------------------------------------------------------------------------
# Helper functions for interpolating multiple control variables
# ---------------------------------------------------------------------------

def multi_exogenous_array(
    time_array,
    time_control_points,
    control_points_dict,
    bounds=None,
    time_step=1.0,
    delay_tau=None,
):
    """Interpolate all control variables from control points to timesteps.

    Parameters
    ----------
    time_array : array
        All simulation timesteps.
    time_control_points : array
        Times at which control values are specified.
    control_points_dict : dict
        Mapping from variable name to its control-point values array.
    bounds : dict or None
        Optional lower/upper bounds per variable for clipping.
    time_step : float
        Integration step size (years).  Required when ``delay_tau`` is given.
    delay_tau : float or None
        When provided, apply a first-order lag with this time constant (years)
        to each interpolated control variable before returning.

    Returns
    -------
    array
        Shape (n_timesteps, n_control_vars). Columns are in the order of
        CONTROL_VARS.
    """
    cols = []
    for var in CONTROL_VARS:
        # Keep control interpolation explicitly linear and JAX-traceable.
        vals = interp(time_array, time_control_points, control_points_dict[var])
        if bounds is not None and var in bounds:
            lb, ub = bounds[var]
            vals = maximum(vals, lb)
            vals = minimum(vals, ub)
        if delay_tau is not None and delay_tau > 0.0:
            vals = smooth_first_order_delay(vals, time_step, delay_tau)
        cols.append(vals)
    # Stack into shape (n_timesteps, n_control_vars)
    return array(cols).T


def smooth_first_order_delay(signal, time_step, tau):
    """Apply a first-order lag (low-pass filter) to a 1-D signal.

    Implements the Euler-discretised first-order ODE

    .. math::

        \\frac{dy}{dt} = \\frac{u - y}{\\tau}

    using the update rule :math:`y_{k+1} = y_k + (dt/\\tau)(u_k - y_k)`.

    The filter is fully JAX-traceable via ``jax.lax.scan`` and therefore
    compatible with JAX autodiff.

    Initial condition: :math:`y_0 = u_0` (no lag at simulation start).

    Parameters
    ----------
    signal : array, shape (n_timesteps,)
        Input signal to smooth.
    time_step : float
        Integration step size :math:`dt` (years).
    tau : float
        Time constant :math:`\\tau` of the first-order delay (years).

    Returns
    -------
    array, shape (n_timesteps,)
        Smoothed output signal.
    """
    alpha = time_step / tau

    def _euler_step(y, u):
        y_next = y + alpha * (u - y)
        return y_next, y_next

    _, smoothed = jax_scan(_euler_step, signal[0], signal)
    return smoothed


# ---------------------------------------------------------------------------
# Objective computation helpers
# ---------------------------------------------------------------------------

def compute_ef(al_table, time, uil, abl):
    """Compute ecological footprint.

    Parameters
    ----------
    al_table : TableFunction
        Arable land table (time-indexed).
    time : float
        Current time step.
    uil : float
        Urban-industrial land (m^2).
    abl : float
        Absorption land (Gha).

    Returns
    -------
    float
        Ecological footprint (normalized).
    """
    al = al_table.interpolate(time)
    ef = (al / 1e9 + uil / 1e9 + abl) / 1.91
    return ef


def compute_hwi(lei_table, le, ei_table, gdpc, gdpi):
    """Compute human welfare index.

    Parameters
    ----------
    lei_table : TableFunction
        Life expectancy index table.
    le : float
        Life expectancy (years).
    ei_table : TableFunction
        Education index table.
    gdpc : float
        GDP per capita (USD).
    gdpi : float
        GDP index (dimensionless).

    Returns
    -------
    float
        Human welfare index (dimensionless, in [0, 1]).
    """
    lei = lei_table.interpolate(le)
    ei = ei_table.interpolate(gdpc)
    hwi = (lei + ei + gdpi) / 3
    return hwi


def compute_gdpc(gdpc_table, iopc):
    """Compute GDP per capita."""
    gdpc = gdpc_table.interpolate(iopc)
    return gdpc


def compute_abl(ppgr, ghup):
    """Compute absorption land."""
    abl = ppgr * ghup
    return abl


def compute_gdpi(gdpc):
    """Compute GDP index."""
    gdpi = (log(gdpc) - log(24)) / (log(9508) - log(24))
    return gdpi


# ---------------------------------------------------------------------------
# World3 model with 3 industrial-output allocation fractions as exogenous inputs
# ---------------------------------------------------------------------------

class WorldOptMulti(SystemDynamicsModel):
    """World3 model with 3 industrial-output allocation fractions as exogenous inputs.

    In the original World3 model the following variables are computed from
    other system outputs via look-up tables or algebraic expressions:

    - Agriculture: fioaa
    - Capital:     fioac, fioas

    In this WorldOptMulti model these three variables are instead provided by
    an external optimization algorithm via the exogenous input array.  All
    other model logic (including falm, fiald, dcfs, fsafc) is unchanged and
    computed endogenously.

    Additional computed outputs added for optimization objectives:

    - ef   : ecological footprint
    - hwi  : human welfare index
    - abl  : absorption land
    - gdpi : GDP index
    - gdpc : GDP per capita
    """

    def __init__(self):
        """Initialize WorldOptMulti SystemDynamicsModel object."""
        world3 = merge_systems(
            [Agriculture(), Capital(), Pollution(), Population(), Resource()]
        )

        # Add extra constants needed for EF/HWI computation
        world3_constants = world3.constants
        world3_constants.extend(["ghup", "uil"])

        # Move 3 industrial-output allocation fractions from outputs → exogenous
        exogenous = world3.exogenous
        for var in CONTROL_VARS:
            exogenous.append(var)

        outputs = world3.outputs
        for var in CONTROL_VARS:
            outputs.pop(var)

        # Add EF/HWI objective outputs
        outputs.update({
            "ef": compute_ef,
            "hwi": compute_hwi,
            "abl": compute_abl,
            "gdpi": compute_gdpi,
            "gdpc": compute_gdpc,
        })

        names_to_fullnames = world3.names_to_fullnames
        names_to_fullnames.update({
            "ef":   "ecological footprint",
            "hwi":  "human welfare index",
            "abl":  "absorption land (Gha)",
            "gdpi": "GDP index",
            "gdpc": "GDP per capita",
            "ghup": "Gha per unit of pollution",
        })

        super().__init__(
            states=world3.states,
            constants=world3_constants,
            exogenous=exogenous,
            delays=world3.delays,
            outputs=outputs,
            names_to_fullnames=names_to_fullnames,
        )


# ---------------------------------------------------------------------------
# GEMSEO simulation discipline wrapping WorldOptMulti
# ---------------------------------------------------------------------------

class MultiSimulationDiscipline(JAXDiscipline):
    """JAXDiscipline wrapping a WorldOptMulti simulation.

    Inputs
    ------
    For each variable in CONTROL_VARS, one 1-D input array of control-point
    values (named ``<var>_control_points``).

    Outputs
    -------
    All states and outputs of the WorldOptMulti model, plus ``time`` and
    ``objective``.
    """

    def __init__(
        self,
        time_initial,
        time_final,
        time_step,
        initial_state,
        static_inputs,
        time_control_points,
        objective,
    ):
        """Initialize MultiSimulationDiscipline.

        Parameters
        ----------
        time_initial : float
            Start of simulation (e.g. 1900.0).
        time_final : float
            End of simulation (e.g. 2100.0).
        time_step : float
            Integration step size (e.g. 1.0 year).
        initial_state : dict
            Initial values for every state variable.
        static_inputs : dict
            Static inputs (constants + table objects).
        time_control_points : array
            Times at which control variable values are specified.
        objective : str
            Either "hwi" (maximize) or "ef" (minimize).
        """
        self.__objective = objective

        self.__model = WorldOptMulti()
        self.__model.make_output_chain(
            static_inputs=static_inputs,
            plot_coupling_graph=False,
        )

        self.__time_initial = time_initial
        self.__time_final = time_final
        self.__time_step = time_step
        self.__time_array = append(
            arange(time_initial, time_final, time_step),
            time_final,
        )
        self.__initial_state = initial_state
        self.__time_control_points = time_control_points

        # Pre-compute time-discount weights: discount(t) = 1/(1+r)^(t-t0)
        self.__discount_weights = power(
            1.0 / (1.0 + DISCOUNT_RATE),
            self.__time_array - time_initial,
        )

        # Input / output names for GEMSEO discipline
        input_names = [f"{var}_control_points" for var in CONTROL_VARS]
        output_names = list(self.__model.outputs.keys())
        output_names.extend(self.__model.states)
        output_names.extend(["time", "objective", "obj_hwi", "obj_ef"])
        # Control variables are exogenous (not in model outputs) but we
        # re-inject their time-series in simulation() so they are accessible.
        output_names.extend(CONTROL_VARS)

        default_inputs = {
            f"{var}_control_points": np_ones(time_control_points.shape) * CONTROL_DEFAULTS[var]
            for var in CONTROL_VARS
        }

        super().__init__(
            function=self.simulation,
            input_names=input_names,
            output_names=output_names,
            default_inputs=default_inputs,
        )

    def simulation(self, input_data):
        """Run the World3 simulation for given control-point values.

        Parameters
        ----------
        input_data : dict
            Contains ``<var>_control_points`` for each variable in
            CONTROL_VARS.

        Returns
        -------
        dict
            All model outputs, states, ``time``, ``objective``,
            ``obj_hwi``, and ``obj_ef``.
        """
        # Unpack and interpolate each control variable to simulation timesteps,
        # then smooth with a first-order lag to avoid abrupt step-changes.
        control_points_dict = {
            var: input_data[f"{var}_control_points"]
            for var in CONTROL_VARS
        }
        exo = multi_exogenous_array(
            self.__time_array,
            self.__time_control_points,
            control_points_dict,
            bounds=CONTROL_BOUNDS,
            time_step=self.__time_step,
            delay_tau=CONTROL_DELAY_TAU,
        )

        solver = EulerSolver(
            jit(self.__model.rhs_as_array),
            self.__time_initial,
            self.__time_final,
            self.__time_step,
        )

        initial_state_concat = concatenate(
            [atleast_1d(self.__initial_state[s]) for s in self.__model.states]
        )
        _, state = solver.solve_ivp(initial_state_concat, exo)
        results = vmap(self.__model.compute_timestep)(
            solver.time_vector, state, exo
        )

        # Both scalar objectives (always computed for multi-objective support).
        # obj_hwi: negative discounted (HWI × population) sum — minimising this
        #          maximises *total* welfare (per-capita HWI × number of people),
        #          removing the perverse incentive to depopulate to keep
        #          per-capita HWI high.
        # obj_ef:  positive discounted EF sum — minimising this minimises EF.
        #          (EF is already a worldwide aggregate; do NOT multiply by pop.)
        # Both objectives are normalised by their initial-time value
        # (POP(t0) and EF(t0)) so they are dimensionless, scale-invariant to
        # initial conditions, and have comparable numerical magnitude.
        pop_t0 = results["pop"][0]
        ef_t0 = results["ef"][0]
        # NOTE (reproducibility): ``results["hwi"]``, ``["pop"]`` and ``["ef"]`` have
        # shape (n, 1) while ``discount_weights`` has shape (n,), so the products
        # below broadcast to (n, n) and the sum equals sum(weights) * sum(series):
        # the 2 % discount rate rescales the objective (by ~44.1) but does not
        # weight the years.  The published ISDC 2026 results (Table 2, Figs 16-18)
        # were produced with exactly this expression, so it is kept unchanged.
        obj_hwi = -jnp_sum(self.__discount_weights * results["hwi"] * results["pop"]) / pop_t0
        obj_ef = jnp_sum(self.__discount_weights * results["ef"]) / ef_t0
        results["obj_hwi"] = obj_hwi
        results["obj_ef"] = obj_ef

        # Re-inject the exogenous control-variable trajectories so that
        # downstream code (e.g. allocation stackplots) can access fioaa,
        # fioac, and fioas even though they were removed from model outputs.
        for i, var in enumerate(CONTROL_VARS):
            results[var] = exo[:, i]

        # Single scalar "objective" for backward-compatible single-objective use.
        if self.__objective == "hwi":
            results["objective"] = obj_hwi
        else:
            results["objective"] = obj_ef

        return results


# ---------------------------------------------------------------------------
# Feasibility constraint discipline
# ---------------------------------------------------------------------------

class AllocationConstraintDiscipline(JAXDiscipline):
    """Discipline enforcing the industrial-output allocation constraint.

    Computes :math:`g_k = fioaa_k + fioac_k + fioas_k - 1.0` for every
    control point *k*.  The constraint is feasible when all components are
    :math:`\\le 0`, ensuring that the fraction of industrial output allocated
    to industry (:math:`fioai = 1 - fioaa - fioac - fioas`) remains
    non-negative.

    Parameters
    ----------
    n_pts : int
        Number of control points (length of each ``*_control_points`` input
        vector).
    """

    def __init__(self, n_pts: int):
        def _compute(input_data):
            fioaa = input_data["fioaa_control_points"]
            fioac = input_data["fioac_control_points"]
            fioas = input_data["fioas_control_points"]
            # g[k] <= 0 ⟺ fioaa[k] + fioac[k] + fioas[k] <= 1.0
            g = fioaa + fioac + fioas - 1.0
            return {"allocation_constraint": g}

        super().__init__(
            function=_compute,
            input_names=["fioaa_control_points", "fioac_control_points", "fioas_control_points"],
            output_names=["allocation_constraint"],
            default_inputs={
                "fioaa_control_points": np_ones(n_pts) * CONTROL_DEFAULTS["fioaa"],
                "fioac_control_points": np_ones(n_pts) * CONTROL_DEFAULTS["fioac"],
                "fioas_control_points": np_ones(n_pts) * CONTROL_DEFAULTS["fioas"],
            },
        )


# ---------------------------------------------------------------------------
# Baseline / calibrated comparison helpers
# ---------------------------------------------------------------------------

# Control points covering the full 1900–2100 simulation horizon (decadal).
_TIME_CONTROL_POINTS_1900 = np_array([
    1900., 1910., 1920., 1930., 1940., 1950.,
    1960., 1970., 1980., 1990., 2000., 2010.,
    2020., 2030., 2040., 2050., 2060., 2070.,
    2080., 2090., 2100.,
])

# Control points for optimisation windows starting in 2000.
_TIME_CONTROL_POINTS_2000 = np_array([
    2000., 2010., 2020., 2030., 2040., 2050.,
    2060., 2070., 2080., 2090., 2100.,
])


def extract_state_at_year(sim_result, target_year, state_names, time_initial=1900.0, time_step=1.0):
    """Extract the World3 state dictionary at a specific simulation year.

    Parameters
    ----------
    sim_result : dict
        Simulation result as returned by :meth:`MultiSimulationDiscipline.simulation`
        or :func:`run_calibrated_comparison`.  Each key maps to a 1-D (or 2-D
        for multi-order delays) array over simulation timesteps.
    target_year : float
        Year for which the state is requested.  Must fall within the simulation
        window.
    state_names : list[str]
        Ordered list of state variable names (e.g. ``WorldOptMulti().states``).
    time_initial : float
        Simulation start year (used to compute the time index).
    time_step : float
        Integration step size in years.

    Returns
    -------
    dict
        Mapping from each state name to its value at *target_year*.  Multi-order
        delay states (e.g. ``ppgr_delay``, shape ``(n, order)``) are returned as
        a Python list of floats.
    """
    idx = int(round((target_year - time_initial) / time_step))
    state = {}
    for s in state_names:
        v = sim_result[s][idx]
        if hasattr(v, "tolist"):
            state[s] = v.tolist()
        elif hasattr(v, "__len__"):
            state[s] = list(float(x) for x in v)
        else:
            state[s] = float(v)
    return state


def run_calibrated_comparison(
    calibrated_constants_dict=None,
    time_initial=1900.0,
    time_final=2100.0,
    time_step=1.0,
):
    """Run the standard World3 as the calibrated (BAU) baseline.

    Uses the unmodified World3 model where *all* variables — including the
    three industrial-output allocation fractions ``fioaa``, ``fioac`` and
    ``fioas`` — are computed **endogenously** from the model equations.
    This gives realistic, time-varying control-variable trajectories for
    comparison plots, in contrast to the WorldOptMulti approach where these
    fractions are held at constant default values.

    HWI and EF are post-computed from the simulation outputs so that the
    returned dict matches the format expected by downstream plotting helpers.

    Parameters
    ----------
    calibrated_constants_dict : dict or None
        Mapping ``{constant_name: value}`` of calibrated World3 constants.
        Keys not present in the module-level :data:`constants` dict are
        silently ignored.  When ``None``, nominal constants are used.
    time_initial : float
        Unused; the simulation always runs from 1900 (retained for API
        compatibility).
    time_final : float
        Simulation end year.
    time_step : float
        Integration step size (years).

    Returns
    -------
    dict
        Full simulation result keyed by variable name, including time-varying
        ``fioaa``, ``fioac``, ``fioas``, and post-computed ``hwi``, ``ef``,
        ``obj_hwi``, ``obj_ef``.
    """
    from jax_sd.world3.world3 import World3 as StandardWorld3

    opt_constants = dict(constants)
    if calibrated_constants_dict is not None:
        for name, val in calibrated_constants_dict.items():
            if name in opt_constants:
                opt_constants[name] = val

    static_inputs = {k: v for k, v in opt_constants.items()}
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})

    # Run the standard (unmodified) World3 — fioaa/fioac/fioas vary in time.
    model = StandardWorld3()
    model.make_output_chain(static_inputs=static_inputs, plot_coupling_graph=False)
    result = model.run_simulation(1900.0, time_final, time_step, initial_state_1900)

    # Post-compute HWI and EF using the module-level table functions.
    time_arr = array(result["time"])
    le_arr = array(result["le"])
    iopc_arr = array(result["iopc"])
    ppgr_arr = array(result["ppgr"])
    ghup_val = constants["ghup"]
    uil_val = constants["uil"]

    def _hwi_ef_at_t(t, le, iopc, ppgr):
        gdpc = compute_gdpc(table_gdpc, iopc)
        gdpi = compute_gdpi(gdpc)
        abl = compute_abl(ppgr, ghup_val)
        hwi = compute_hwi(table_lei, le, table_ei, gdpc, gdpi)
        ef = compute_ef(table_al, t, uil_val, abl)
        return hwi, ef

    hwi_arr, ef_arr = vmap(_hwi_ef_at_t)(time_arr, le_arr, iopc_arr, ppgr_arr)
    result["hwi"] = hwi_arr
    result["ef"] = ef_arr

    # Discounted objectives (for Pareto front display and multi-obj comparison).
    # obj_hwi uses HWI × population so the calibrated baseline is comparable
    # to the optimiser's total-welfare objective (see MultiSimulationDiscipline).
    # Both objectives are normalised by their initial-time value so they are
    # dimensionless and on a comparable magnitude scale.
    discount_weights = power(1.0 / (1.0 + DISCOUNT_RATE), time_arr - 1900.0)
    pop_arr = array(result["pop"])
    pop_t0 = pop_arr[0]
    ef_t0 = ef_arr[0]
    obj_hwi = -jnp_sum(discount_weights * hwi_arr * pop_arr) / pop_t0
    obj_ef = jnp_sum(discount_weights * ef_arr) / ef_t0
    result["obj_hwi"] = obj_hwi
    result["obj_ef"] = obj_ef
    result["objective"] = obj_hwi

    return result


def run_bau_simulation(
    time_initial=1900.0,
    time_final=2100.0,
    time_step=1.0,
):
    """Run a Business-As-Usual (BAU) simulation with nominal (default) constants.

    Thin wrapper around :func:`run_calibrated_comparison` with
    ``calibrated_constants_dict=None`` for backward compatibility.

    Parameters
    ----------
    time_initial : float
        Unused (retained for API compatibility).  The simulation always runs
        from 1900.0.
    time_final : float
        Simulation end year.
    time_step : float
        Integration step (e.g. 1.0 year).

    Returns
    -------
    dict
        Simulation results at each time step.
    """
    return run_calibrated_comparison(
        calibrated_constants_dict=None,
        time_final=time_final,
        time_step=time_step,
    )


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_scenario_comparison(
    results_dict,
    years,
    output_dir,
    filename_prefix,
    title_prefix,
):
    """Save two figures comparing one or more scenarios.

    Two files are written to *output_dir*:

    * ``{filename_prefix}_controls.pdf`` – the 3 industrial-output allocation
      control variables (fioaa, fioac, fioas).
    * ``{filename_prefix}_outputs.pdf`` – 5 sector key outputs + EF + HWI.

    For the calibrated scenario, the control-variable traces show the
    **time-varying** values computed endogenously by the standard World3
    model (not constant default values), giving a realistic comparison
    baseline.

    Parameters
    ----------
    results_dict : dict[str, tuple[array, str, str]]
        Mapping from scenario label to ``(result, color, linestyle)``.
        *result* is the dict returned by
        :meth:`MultiSimulationDiscipline.simulation`.
    years : list[int]
        Year axis (one entry per simulation time step).
    output_dir : str
        Directory in which to save the figures.
    filename_prefix : str
        Prefix for the output file names.
    title_prefix : str
        Prefix for the figure suptitle.
    """
    n_cols = 2

    def _series(result, var):
        """Resample ``result[var]`` onto the integer ``years`` grid using the
        result's own ``time`` vector, so trajectories of different lengths or
        time steps (e.g. the 1900-start calibrated baseline and the 2000-start
        policy runs) align by actual calendar year rather than by array
        position.  This avoids the tail-alignment artefact that otherwise plots
        late-horizon values at the start of the axis."""
        import numpy as _np
        tt = _np.asarray(result["time"]).reshape(-1)
        yy = _np.asarray(result[var]).reshape(-1)
        n = min(tt.shape[0], yy.shape[0])
        return _np.interp(years, tt[:n], yy[:n])

    # ------------------------------------------------------------------ #
    # Figure 1: control variables                                          #
    # ------------------------------------------------------------------ #
    n_ctrl = len(CONTROL_VARS)
    n_rows = (n_ctrl + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3 * n_rows), squeeze=False)
    axes_flat = axes.flatten()

    for i, var in enumerate(CONTROL_VARS):
        ax = axes_flat[i]
        for label, (result, color, ls) in results_dict.items():
            ax.plot(years, _series(result, var), color=color, linestyle=ls, label=label)
        ax.set_ylabel(var)
        ax.legend(fontsize=8)
    for j in range(n_ctrl, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(f"{title_prefix}: control variables")
    fig.supxlabel("Year")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{filename_prefix}_controls.pdf"))
    plt.close(fig)

    # ------------------------------------------------------------------ #
    # Figure 2: key sector outputs + EF + HWI                             #
    # ------------------------------------------------------------------ #
    out_vars = [(var, label) for var, label, _ in SECTOR_KEY_OUTPUTS]
    out_vars.extend([("ef", "Ecological Footprint"), ("hwi", "Human Welfare Index")])
    n_out = len(out_vars)
    n_rows_out = (n_out + n_cols - 1) // n_cols
    fig2, axes2 = plt.subplots(
        n_rows_out, n_cols, figsize=(12, 3 * n_rows_out), squeeze=False
    )
    axes2_flat = axes2.flatten()

    for i, (var, label) in enumerate(out_vars):
        ax = axes2_flat[i]
        for scenario_label, (result, color, ls) in results_dict.items():
            ax.plot(years, _series(result, var), color=color, linestyle=ls, label=scenario_label)
        ax.set_ylabel(label)
        ax.legend(fontsize=8)
    for j in range(n_out, len(axes2_flat)):
        axes2_flat[j].set_visible(False)

    fig2.suptitle(f"{title_prefix}: sector outputs, EF and HWI")
    fig2.supxlabel("Year")
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, f"{filename_prefix}_outputs.pdf"))
    plt.close(fig2)


def plot_comparison(result_hwi, result_ef, result_cal, years, output_dir):
    """Create three-way comparison plots (HWI-optimal, EF-optimal, Calibrated).

    Saves two figures to *output_dir*:

    * ``comparison_controls.pdf`` – the 3 industrial-output allocation
      control variables (fioaa, fioac, fioas).
    * ``comparison_outputs.pdf`` – 5 sector key outputs + EF + HWI.

    The calibrated baseline shows time-varying fioaa/fioac/fioas trajectories
    (computed endogenously by the standard World3 model), not constant defaults.

    Parameters
    ----------
    result_hwi : dict
        Results from :func:`run_scenario_hwi`.
    result_ef : dict
        Results from :func:`run_scenario_ef`.
    result_cal : dict
        Results from :func:`run_calibrated_comparison` (calibrated baseline).
    years : list[int]
        Year axis.
    output_dir : str
        Directory in which to save the figures.
    """
    results_dict = {
        "Calibrated":  (result_cal, "black",     "--"),
        "HWI-optimal": (result_hwi, "green",    "-"),
        "EF-optimal":  (result_ef,  "steelblue", "-"),
    }
    _plot_scenario_comparison(
        results_dict,
        years,
        output_dir,
        filename_prefix="comparison",
        title_prefix="HWI-optimal vs EF-optimal vs Calibrated",
    )


# ---------------------------------------------------------------------------
# Scenario runners
# ---------------------------------------------------------------------------

class _ScalarObjectiveDiscipline(JAXDiscipline):
    """Expose a single simulation objective (``obj_hwi`` / ``obj_ef``) as ``objective``.

    The optimised objective is produced by this discipline, placed *downstream*
    of :class:`MultiSimulationDiscipline`.  This mirrors the working mNBI Pareto
    setup (:class:`~world3_pareto_simulation.ParetoObjectiveDiscipline`) and the
    calibration chain: optimising a *direct* output of the simulation discipline
    under the MDF formulation returns a zero objective gradient (SLSQP then
    aborts at the first iteration), whereas routing it through a thin downstream
    discipline restores correct control-point gradients.
    """

    def __init__(self, source_output):
        """Build the pass-through.

        Parameters
        ----------
        source_output : str
            Name of the simulation-discipline output to expose, ``"obj_hwi"``
            or ``"obj_ef"``.
        """
        def _identity(input_data):
            return {"scalar_objective": input_data[source_output]}

        super().__init__(
            function=_identity,
            input_names=[source_output],
            output_names=["scalar_objective"],
            default_inputs={source_output: 0.0},
        )


def _reference_control_values(cal_result, time_initial):
    """Return ``{var: value}`` of the calibrated baseline controls at *time_initial*.

    Reads ``fioaa`` / ``fioac`` / ``fioas`` from *cal_result* at the time index
    closest to *time_initial*.  Used to pin (and warm-start) the first control
    point so the optimised trajectories start from the calibrated reference,
    consistently with :func:`world3_pareto_simulation.run_pareto_scenario`.
    """
    t = np_asarray(cal_result["time"]).reshape(-1)
    idx = int(np_argmin(np_abs(t - time_initial)))
    return {
        var: float(np_asarray(cal_result[var]).reshape(-1)[idx])
        for var in CONTROL_VARS
    }


def _build_scenario(
    objective_name,
    time_initial,
    time_final,
    time_step,
    initial_state,
    static_inputs,
    time_control_points,
    ref_control_values=None,
):
    """Build a GEMSEO MDF scenario for a given objective.

    Parameters
    ----------
    objective_name : str
        Either "hwi" or "ef".
    time_initial, time_final, time_step : float
        Simulation horizon and step.
    initial_state : dict
        Initial state dictionary.
    static_inputs : dict
        Tables and constants as static inputs.
    time_control_points : array
        Times at which control values are specified (one value per point per
        variable).
    ref_control_values : dict or None
        Reference control values ``{var: value}`` used to warm-start every
        control point and to *pin* the first control point (its lower and upper
        bounds are set equal to this value, fixing the initial allocation).
        When None, :data:`CONTROL_DEFAULTS` is used instead.  Pinning the first
        point reduces the free design variables from ``3 * n_pts`` to
        ``3 * (n_pts - 1)`` and matches the mNBI Pareto setup.

    Returns
    -------
    tuple[MultiSimulationDiscipline, AllocationConstraintDiscipline, Scenario, DesignSpace]
    """
    n_pts = time_control_points.size

    # Source objective output of the simulation discipline (obj_hwi / obj_ef).
    obj_output = "obj_hwi" if objective_name == "hwi" else "obj_ef"

    disc = MultiSimulationDiscipline(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state=initial_state,
        static_inputs=static_inputs,
        time_control_points=time_control_points,
        objective=objective_name,
    )
    disc.add_differentiated_outputs([obj_output])
    disc.compile_jit(pre_run=False)

    # Route the objective through a thin discipline placed *downstream* of the
    # simulation discipline.  Under the MDF formulation, optimising a *direct*
    # output of the simulation discipline yields a zero objective gradient, so
    # SLSQP aborts at the first iteration ("positive directional derivative for
    # linesearch").  Exposing the objective via a downstream discipline -- the
    # same structure the mNBI Pareto (ParetoObjectiveDiscipline) and the
    # calibration chain already use -- restores correct gradients.
    objective_disc = _ScalarObjectiveDiscipline(obj_output)
    objective_disc.add_differentiated_outputs(["scalar_objective"])
    objective_disc.compile_jit(pre_run=False)

    constraint_disc = AllocationConstraintDiscipline(n_pts)

    design_space = create_design_space()
    for var in CONTROL_VARS:
        lb, ub = CONTROL_BOUNDS[var]
        if ref_control_values is not None and var in ref_control_values:
            ref_val = max(lb, min(ub, ref_control_values[var]))
        else:
            ref_val = CONTROL_DEFAULTS[var]
        # Warm-start every control point at the reference value.
        init_arr = ref_val * np_ones(n_pts)
        # Pin the first control point (fix the initial-decade allocation to the
        # reference): lb[0] == ub[0] removes it from the free design variables.
        lb_arr = lb * np_ones(n_pts)
        ub_arr = ub * np_ones(n_pts)
        lb_arr[0] = ref_val
        ub_arr[0] = ref_val
        design_space.add_variable(
            f"{var}_control_points",
            lower_bound=lb_arr,
            upper_bound=ub_arr,
            value=init_arr,
            size=n_pts,
        )

    scenario = create_scenario(
        [disc, objective_disc, constraint_disc],
        formulation_name="MDF",
        objective_name="scalar_objective",
        design_space=design_space,
    )

    # Feasibility constraint: fioaa + fioac + fioas <= 1.0 at each control
    # point (ensures fioai = 1 - fioaa - fioac - fioas >= 0).
    # SLSQP handles this linear inequality constraint natively.
    scenario.add_constraint("allocation_constraint", constraint_type="ineq")

    return disc, constraint_disc, scenario, design_space


def run_scenario_hwi(
    time_initial=2000.0,
    time_final=2100.0,
    time_step=1.0,
    max_iter=500,
    output_dir="./world3_multi_opt_hwi",
    cal_result=None,
    calibrated_constants_dict=None,
    initial_state=None,
    multistart=False,
):
    """Run the HWI maximization scenario.

    Maximizes the cumulative time-discounted Human Welfare Index over the
    simulation horizon [*time_initial*, *time_final*] using the 3 industrial-
    output allocation control variables (fioaa, fioac, fioas).  The optimization
    starts from year 2000 by default, using the calibrated model's state at
    that year as the initial condition.

    Parameters
    ----------
    time_initial : float
        Optimization start year (default 2000.0).
    time_final : float
        Optimization end year.
    time_step : float
        Integration step (e.g. 1.0 year).
    max_iter : int
        Maximum optimizer iterations.
    output_dir : str
        Directory for saving results.
    cal_result : dict or None
        Pre-computed calibrated comparison simulation (1900–2100) from
        :func:`run_calibrated_comparison`.  When provided, it is used both to
        derive the initial state at *time_initial* (if *initial_state* is None)
        and as the comparison trajectory in the output plots.
        When None and *time_initial* == 2000.0, a default calibrated run is
        performed internally.
    calibrated_constants_dict : dict or None
        Calibrated World3 constants (used when *cal_result* is not supplied to
        run the internal calibrated comparison, and to build the optimization
        model static inputs).
    initial_state : dict or None
        Explicit initial state dict.  When None, the state is extracted from
        *cal_result* at *time_initial*.

    Returns
    -------
    dict
        Simulation result at the optimal solution.
    """
    configure_logger()

    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    # ------------------------------------------------------------------
    # Build static inputs (constants + tables) for the optimization model
    # ------------------------------------------------------------------
    opt_constants = dict(constants)
    if calibrated_constants_dict is not None:
        for name, val in calibrated_constants_dict.items():
            if name in opt_constants:
                opt_constants[name] = val
    static_inputs = {}
    static_inputs.update(opt_constants)
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})

    # ------------------------------------------------------------------
    # Determine initial state and control-point grid
    # ------------------------------------------------------------------
    ref_control_values = None
    if time_initial == 1900.0:
        time_control_points = _TIME_CONTROL_POINTS_1900
        init_state = initial_state_1900
    elif time_initial == 2000.0:
        time_control_points = _TIME_CONTROL_POINTS_2000
        # Ensure a calibrated baseline is available to source the reference
        # control values used to pin/warm-start the first control point.
        if cal_result is None:
            cal_result = run_calibrated_comparison(
                calibrated_constants_dict=calibrated_constants_dict,
                time_final=time_final,
                time_step=time_step,
            )
        if initial_state is not None:
            init_state = initial_state
        else:
            init_state = extract_state_at_year(
                cal_result, 2000.0, WorldOptMulti().states, 1900.0, time_step
            )
        ref_control_values = _reference_control_values(cal_result, time_initial)
    else:
        raise ValueError(f"No initial state available for time_initial={time_initial!r}")

    disc, constraint_disc, scenario, design_space = _build_scenario(
        objective_name="hwi",
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state=init_state,
        static_inputs=static_inputs,
        time_control_points=time_control_points,
        ref_control_values=ref_control_values,
    )

    _base = {"ftol_rel": POLICY_FTOL_REL, "xtol_rel": POLICY_XTOL_REL}
    if multistart:
        scenario.execute(**_ou.multistart_execute_kwargs("SLSQP", base_settings=_base))
    else:
        scenario.execute(algo_name="SLSQP", max_iter=max_iter, **_base)

    # Evaluate at optimal point
    input_opt = {
        name: design_space.get_current_value([name])
        for name in disc.input_grammar.names
    }
    result_opt = disc.simulation(input_opt)

    years = list(range(int(time_initial), int(time_final) + 1))

    # Build scenario dict for the plotting helper
    results_dict = {"HWI-optimal": (result_opt, "green", "-")}
    if cal_result is not None:
        results_dict = {"Calibrated": (cal_result, "black", "--"), **results_dict}

    _plot_scenario_comparison(
        results_dict,
        years,
        output_dir,
        filename_prefix="multi_opt_hwi",
        title_prefix="Maximize discounted HWI",
    )

    with open(os.path.join(output_dir, "multi_opt_hwi_data.pickle"), "wb") as f:
        pickle.dump(result_opt, f)

    return result_opt


def run_scenario_ef(
    time_initial=2000.0,
    time_final=2100.0,
    time_step=1.0,
    max_iter=500,
    output_dir="./world3_multi_opt_ef",
    cal_result=None,
    calibrated_constants_dict=None,
    initial_state=None,
    multistart=False,
):
    """Run the EF minimization scenario.

    Minimizes the cumulative time-discounted Ecological Footprint over the
    simulation horizon [*time_initial*, *time_final*] using the 3 industrial-
    output allocation control variables (fioaa, fioac, fioas).  The optimization
    starts from year 2000 by default, using the calibrated model's state at
    that year as the initial condition.

    Parameters
    ----------
    time_initial : float
        Optimization start year (default 2000.0).
    time_final : float
        Optimization end year.
    time_step : float
        Integration step (years).
    max_iter : int
        Maximum optimizer iterations.
    output_dir : str
        Directory for saving results.
    cal_result : dict or None
        Pre-computed calibrated comparison simulation (1900–2100) from
        :func:`run_calibrated_comparison`.  Used to derive the initial state
        at *time_initial* and as comparison trajectory in plots.
    calibrated_constants_dict : dict or None
        Calibrated World3 constants.
    initial_state : dict or None
        Explicit initial state dict.  When None, extracted from *cal_result*.

    Returns
    -------
    dict
        Simulation result at the optimal solution.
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
    ref_control_values = None
    if time_initial == 1900.0:
        time_control_points = _TIME_CONTROL_POINTS_1900
        init_state = initial_state_1900
    elif time_initial == 2000.0:
        time_control_points = _TIME_CONTROL_POINTS_2000
        # Ensure a calibrated baseline is available to source the reference
        # control values used to pin/warm-start the first control point.
        if cal_result is None:
            cal_result = run_calibrated_comparison(
                calibrated_constants_dict=calibrated_constants_dict,
                time_final=time_final,
                time_step=time_step,
            )
        if initial_state is not None:
            init_state = initial_state
        else:
            init_state = extract_state_at_year(
                cal_result, 2000.0, WorldOptMulti().states, 1900.0, time_step
            )
        ref_control_values = _reference_control_values(cal_result, time_initial)
    else:
        raise ValueError(f"No initial state available for time_initial={time_initial!r}")

    disc, constraint_disc, scenario, design_space = _build_scenario(
        objective_name="ef",
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state=init_state,
        static_inputs=static_inputs,
        time_control_points=time_control_points,
        ref_control_values=ref_control_values,
    )

    _base = {"ftol_rel": POLICY_FTOL_REL, "xtol_rel": POLICY_XTOL_REL}
    if multistart:
        scenario.execute(**_ou.multistart_execute_kwargs("SLSQP", base_settings=_base))
    else:
        scenario.execute(algo_name="SLSQP", max_iter=max_iter, **_base)

    # Evaluate at optimal point
    input_opt = {
        name: design_space.get_current_value([name])
        for name in disc.input_grammar.names
    }
    result_opt = disc.simulation(input_opt)

    years = list(range(int(time_initial), int(time_final) + 1))

    # Build scenario dict for the plotting helper
    results_dict = {"EF-optimal": (result_opt, "steelblue", "-")}
    if cal_result is not None:
        results_dict = {"Calibrated": (cal_result, "black", "--"), **results_dict}

    _plot_scenario_comparison(
        results_dict,
        years,
        output_dir,
        filename_prefix="multi_opt_ef",
        title_prefix="Minimize discounted EF",
    )

    with open(os.path.join(output_dir, "multi_opt_ef_data.pickle"), "wb") as f:
        pickle.dump(result_opt, f)

    return result_opt


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(
    time_initial=2000.0,
    time_final=2100.0,
    time_step=1.0,
    calibrated_constants_dict=None,
    multistart=False,
):
    """Run calibrated comparison and both optimization scenarios, then save plots.

    Workflow
    --------
    1. Run :func:`run_calibrated_comparison` from 1900 to *time_final* using
       *calibrated_constants_dict* (or nominal constants if None).
    2. Extract the World3 state at *time_initial* (year 2000 by default) from
       the calibrated simulation — this becomes the starting point for the
       optimization.
    3. Run the HWI maximization and EF minimization scenarios from *time_initial*.
    4. Generate three-way comparison plots (HWI-optimal, EF-optimal, Calibrated).

    Parameters
    ----------
    time_initial : float
        Optimization start year (default 2000.0).
    time_final : float
        Simulation end year.
    time_step : float
        Integration step (e.g. 1.0 year).
    calibrated_constants_dict : dict or None
        Calibrated World3 constants from :func:`world3_calibration.main`.
        When None, nominal (BAU) constants are used as the baseline.

    Returns
    -------
    tuple[dict, dict, dict]
        ``(result_hwi, result_ef, cal_result)``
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

    # Extract the state at time_initial for the optimization starting point
    init_state = extract_state_at_year(
        cal_result, time_initial, WorldOptMulti().states, 1900.0, time_step
    )

    print()
    print("=" * 60)
    print("Scenario 1: Maximize cumulative time-discounted HWI")
    print("=" * 60)
    result_hwi = run_scenario_hwi(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        cal_result=cal_result,
        calibrated_constants_dict=calibrated_constants_dict,
        initial_state=init_state,
        multistart=multistart,
    )
    print("HWI scenario complete.")

    print()
    print("=" * 60)
    print("Scenario 2: Minimize cumulative time-discounted EF")
    print("=" * 60)
    result_ef = run_scenario_ef(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        cal_result=cal_result,
        calibrated_constants_dict=calibrated_constants_dict,
        initial_state=init_state,
        multistart=multistart,
    )
    print("EF scenario complete.")

    # Combined three-way comparison plots
    years = list(range(int(time_initial), int(time_final) + 1))
    comparison_dir = "./world3_multi_opt_comparison"
    if not os.path.isdir(comparison_dir):
        os.mkdir(comparison_dir)
    plot_comparison(result_hwi, result_ef, cal_result, years, comparison_dir)
    print(f"Three-way comparison plots saved to {comparison_dir!r}.")

    return result_hwi, result_ef, cal_result


if __name__ == "__main__":
    _variant = sys.argv[1] if len(sys.argv) > 1 else "bau"
    main(multistart=(_variant == "multistart"))
