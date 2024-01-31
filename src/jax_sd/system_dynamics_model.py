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
r"""System Dynamics Model.

The generic form of the system is defined as:

.. math::

    y(t) = f(t, s(t), e(t), c)
    \frac{ds}{dt}(t) = g(y(t))

where :math:`t` is the time, :math:`s(t)` is the time-dependant system state,
:math:`e(t)` is the time-dependant exogenous input (or control), :math:`y(t)` is the
time-dependant output, :math:`c` is a time-invariant constant (or parameter), :math:`f`
is the output function, and :math:`g` the state dynamics function.

We chose to highlight the state dynamics as a function of the  :math:`y(t)`
"""
from __future__ import annotations

from inspect import getfullargspec
from typing import Any
from typing import Callable
from typing import Sequence
from typing import Union

from gemseo import MDODiscipline
from gemseo import create_mda
from gemseo import generate_coupling_graph
from gemseo.core.coupling_structure import MDOCouplingStructure
from gemseo.disciplines.auto_py import AutoPyDiscipline
from gemseo.mda.gauss_seidel import MDAGaussSeidel
from gemseo.mda.newton_raphson import MDANewtonRaphson
from gemseo.problems.scalable.linear.disciplines_generator import (
    create_disciplines_from_desc,
)
from jax import Array
from jax import jacfwd
from jax import jit
from jax import vmap
from jax.numpy import array
from jax.numpy import atleast_1d
from jax.numpy import atleast_2d
from jax.numpy import concatenate
from jax.numpy import empty
from jax.numpy import ones
from jax.tree_util import Partial
from numpy import ndarray
from numpy import array as np_array

from gemseo_jax.auto_jax_discipline import AutoJAXDiscipline
from gemseo_jax.jax_chain import JAXChain
from gemseo_jax.jax_discipline import InputDataType
from gemseo_jax.jax_discipline import JAXDiscipline

from jax_sd.delay import Delay
from jax_sd.euler import EulerSolver
from jax_sd.table_function import TableFunction
from jax_sd.types import ArrayType


def merge_systems(systems: list[SystemDynamicsModel]):
    """Merge SystemDynamicsModel objects."""
    states = []
    constants = []
    exogenous = []
    delays = {}
    outputs = {}
    names_to_fullnames = {}

    for sys in systems:
        states.extend([var for var in sys.states if var not in states])
        constants.extend([var for var in sys.constants if var not in constants])
        exogenous.extend([var for var in sys.exogenous if var not in exogenous])
        delays.update(
            {var: val for var, val in sys.delays.items() if var not in delays.keys()}
        )
        outputs.update(
            {var: val for var, val in sys.outputs.items() if var not in outputs.keys()}
        )
        names_to_fullnames.update(
            {
                var: val
                for var, val in sys.names_to_fullnames.items()
                if var not in names_to_fullnames.keys()
            }
        )

    true_exogenous = [
        var for var in exogenous if var not in list(outputs.keys()) + states
    ]

    return SystemDynamicsModel(
        states=states,
        constants=constants,
        exogenous=true_exogenous,
        delays=delays,
        outputs=outputs,
        names_to_fullnames=names_to_fullnames,
    )


class SystemDynamicsModel:
    """System Dynamics model."""

    _rates_suffix: str = "_rate"

    _delays_suffix: str = "_delay"

    states: list[str]

    constants: list[str]

    exogenous: list[str]

    outputs: dict[str:Callable]

    delays: dict[str:Delay]

    names_to_fullnames: dict[str:str] | None

    state_sizes: dict[str:int]

    state_indexes: dict[str: ndarray]

    chain: JAXChain

    chain_1st_step: JAXChain

    def __init__(
        self,
        states: list[str],
        constants: list[str],
        exogenous: list[str],
        delays: dict[str:Delay],
        outputs: dict[str:Callable],
        names_to_fullnames: dict[str:str] | None = None,
        state_sizes: dict[str:int] | None = None,
    ):
        """Initialize SystemDynamicsModel object."""
        self.states = []
        self.constants = []
        self.exogenous = []
        self.delays = {}
        self.outputs = {}
        self.initial_state = {}
        self.names_to_fullnames = {}
        # self.exogenous_timetables = {}

        self.set_all_names(
            states,
            constants,
            exogenous,
            delays,
            outputs,
            names_to_fullnames,
        )

        if state_sizes and state_sizes is not None:
            assert all([var in self.states for var in state_sizes.keys()])
            self.state_sizes = state_sizes
        else:
            self.state_sizes = {
                s: 1 if s not in self.delays.keys() else self.delays[s].order
                for s in self.states
            }

        self.make_state_indexes()
        # self.static_inputs = {f"{d}_obj": obj for d, obj in self.delays.items()}
        # only delay objects are pre-set as static

        # self.make_partial_functions()
        #
        # if exogenous_timetables and exogenous_timetables is not None:
        #     self.set_exogenous_timetables(exogenous_timetables)

    def set_all_names(
        self,
        states: list[str],
        constants: list[str],
        exogenous: list[str],
        delays: dict[str:Delay],
        outputs: dict[str:Callable],
        names_to_fullnames: dict[str:str] | None = None,
    ):
        """Set all names."""
        self.constants = constants
        self.exogenous = exogenous
        self.states = states
        self.delays = delays

        for var in delays.keys():
            if var not in states:
                self.states.append(var)
                names_to_fullnames[
                    var
                ] = f"({delays[var].input_name}) {delays[var].order}-order delay"

        # Assert state rates are in outputs ...
        in_out = [f"{s}{self._rates_suffix}" for s in states]
        for var in in_out:
            if var not in outputs:
                raise RuntimeError(f"{var} must be added to system outputs.")
        # ... and that states are not outputs (computed through integration)
        for var in states:
            if var in outputs:
                raise RuntimeError(f"{var} is a state and must not be a system output.")
        self.outputs = outputs

        # Assert all variables are in names_to_fullnames
        # (except exogenous and state rates)
        in_names = states + constants + list(outputs.keys())
        for var in in_names:
            if var.removesuffix(self._rates_suffix) not in states:
                # No need to check for state_rate's
                if var not in names_to_fullnames:
                    raise RuntimeError(f"{var} is missing its fullname")
        self.names_to_fullnames = names_to_fullnames
        # Add rates to names to fullnames
        self.names_to_fullnames.update(
            **{
                f"{var}{self._rates_suffix}": f"d/dt ({names_to_fullnames[var]})"
                for var in states
            }
        )

    def make_state_indexes(self):
        """Set state indexes."""
        state_indexes = {}
        next_index = 0
        for s, size in self.state_sizes.items():
            state_indexes[s] = np_array(range(next_index, next_index + size))
            next_index += size

        self.state_indexes = state_indexes

    def get_system_order(self):
        """Get order of the system."""
        return self.state_indexes[self.states[-1]][-1] + 1

    def make_output_chain(
        self,
        static_inputs: dict[str: Any] | None = None,
        plot_coupling_graph: bool = False,
    ):
        """Make JaxChain."""
        if static_inputs is None:
            static_inputs = {}
        static_inputs = {
            **static_inputs, **{f"{d}_obj": obj for d, obj in self.delays.items()}
        }
        disciplines = [
            AutoJAXDiscipline(func, static_input_data=static_inputs, name=out)
            for out, func in self.outputs.items()
        ]

        self.chain = JAXChain(disciplines)

        # In an SD simulation, delays are treated as N-dimensional states, so in each
        # step they are computed from time-integration solver and their rates are
        # calculated and sent back to solver.
        # But in the first time-step there is no information on initial state for these
        # variables, the standard SD practice is to assume delays are equal to their
        # respective inputs, but this means that the system state (inputs at each step)
        # is dependent on output values at same step.
        # In order to correctly account for this dependence we solve the MDA at this
        # first step (instead of just making some ad-hoc iterations before
        # time-integration begins)
        def no_delay_function(input_data: InputDataType) -> InputDataType:
            return {
                delay_obj.output_name: input_data[delay_obj.input_name]
                for delay_obj in self.delays.values()
            }

        disciplines_1st_step = [JAXDiscipline(
            no_delay_function,
            [delay_obj.input_name for delay_obj in self.delays.values()],
            [delay_obj.output_name for delay_obj in self.delays.values()],
            {delay_obj.input_name: 0.0 for delay_obj in self.delays.values()},
            name="DELAYS",
        )]
        disciplines_1st_step.extend(
            [
                AutoJAXDiscipline(func, static_input_data=static_inputs, name=out)
                for out, func in self.outputs.items()
                # except the delay outputs
                if out not in [f"{state}{self._rates_suffix}" for state in self.states]
                and out not in [
                       delay_obj.output_name for delay_obj in self.delays.values()
                ]
            ]
        )
        self.chain_1st_step = JAXChain(disciplines_1st_step)

        if plot_coupling_graph:
            chain_disciplines = create_disciplines_from_desc([
                (
                    "ODE SOLVER",
                    ["d(states)/dt"],
                    ["states"],
                ),
                (
                    "STATES",
                    ["states"],
                    [s for s in self.states],
                ),
                (
                    "STATE RATES",
                    [f"{s}{self._rates_suffix}" for s in self.states],
                    ["d(states)/dt"],
                ),
            ])
            chain_disciplines.extend(disciplines)
            generate_coupling_graph(
                chain_disciplines, f"{self.__class__.__name__}_coupling_graph.png"
            )

            chain_disciplines_1st_step = create_disciplines_from_desc(
                [
                    (
                        "PURE STATES",
                        ["states"],
                        [s for s in self.states if s not in self.delays.keys()],
                    ),
                ]
            )
            chain_disciplines_1st_step.extend(disciplines_1st_step)
            generate_coupling_graph(
                chain_disciplines_1st_step,
                f"{self.__class__.__name__}_coupling_graph_1st_step.png",
            )

    def first_step_delays(
        self,
        initial_guess: dict[str, ArrayType],
        time_initial: float,
    ):
        """Solve first step MDA to find initial state for delay variables."""
        if MDOCouplingStructure.is_self_coupled(self.chain_1st_step):
            mda = MDAGaussSeidel(
                [self.chain_1st_step],
                max_mda_iter=50,
                tolerance=1e-5,  # 1e-4 is enough precision, but 1e-5 has no bumps
                over_relax_factor=0.98,
                grammar_type=MDODiscipline.GrammarType.SIMPLE,
            )
            input_data = {
                name: np_array([value]) for name, value in initial_guess.items()
                if name not in self.delays.keys()
            }
            input_data.update({
                delay_obj.output_name: np_array([initial_guess[delay]])
                if delay_obj.order == 1 else np_array([initial_guess[delay][0]])
                for delay, delay_obj in self.delays.items()
            })
            input_data["time"] = np_array([time_initial])
            res = mda.execute(input_data)
            mda.plot_residual_history(
                save=True, filename="convergence-1st-step.png"
            )
        else:
            res = initial_guess

        return res

    # TODO:
    # def optimize_exogenous(
    #     self,
    #     exogenous_to_optimize,
    #     n_control_points,
    #     time_initial,
    #     time_final,
    #     time_step,
    #     initial_state,
    #     non_opt_exogenous_array,
    # ):

    def run_simulation(
        self,
        time_initial,
        time_final,
        time_step,
        initial_state,
        exogenous_array=None,
        initial_guess=None,
    ):
        solver = EulerSolver(
            jit(self.rhs_as_array), time_initial, time_final, time_step
        )
        if exogenous_array is None:
            exogenous_array = empty((len(solver.time_vector),))

        # Launch 1st step MDA if necessary and update delay initial state
        if initial_guess is None:
            initial_guess = {}
        initial_guess.update(initial_state)
        results_1st_step = self.first_step_delays(initial_guess, time_initial)
        initial_state.update({
            delay: results_1st_step[delay_obj.output_name] * ones(delay_obj.order)
            for delay, delay_obj in self.delays.items()
        })

        initial_state_concat = concatenate(
            [atleast_1d(initial_state[s]) for s in self.states]
        )
        states = solver.solve_ivp(initial_state_concat, exogenous_array)
        results = vmap(self.compute_timestep)(
            solver.time_vector, states, atleast_2d(exogenous_array).T
        )
        return results

    def compute_timestep(
        self, time: ArrayType, state: ArrayType, exogenous: ArrayType=None,
    ):
        # Pack states and exogenous and pack into input_data dict
        input_data = {"time": time}
        input_data.update({s: state[self.state_indexes[s]] for s in self.states})
        if len(self.exogenous)!=0:
            input_data.update({e: exogenous[i] for i, e in enumerate(self.exogenous)})

        # Compute
        values = self.chain.compute_all(input_data)
        return {**input_data, **values}

    def rhs_as_array(
        self, time: ArrayType, state: ArrayType, exogenous: ArrayType
    ):
        """Right-hand side function."""
        values = self.compute_timestep(time, state, atleast_1d(exogenous))
        state_rate = concatenate(
            [atleast_1d(values[f"{s}{self._rates_suffix}"]) for s in self.states]
        )
        return state_rate  # , values
