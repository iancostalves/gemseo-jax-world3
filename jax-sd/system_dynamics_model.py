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

from gemseo.core.coupling_structure import MDOCouplingStructure
from gemseo.disciplines.auto_py import AutoPyDiscipline
from gemseo.problems.scalable.linear.disciplines_generator import (
    create_disciplines_from_desc,
)
from jax import Array
from jax import jacfwd
from jax import jit
from jax.numpy import array
from jax.numpy import atleast_1d
from jax.numpy import atleast_2d
from jax.numpy import concatenate
from jax.tree_util import Partial
from numpy import ndarray
from numpy import array as np_array

from .delay import Delay
from .table_function import TableFunction

DataType = Union[float, Sequence[float], ndarray, Array]
ArrayType = Union[ndarray, Array]


def merge_systems(systems: list[SystemDynamicsModel]):
    """Merge SystemDynamicsModel objects."""
    states = []
    constants = {}
    exogenous = []
    table_functions = {}
    delays = {}
    outputs = {}
    initial_state = {}
    names_to_fullnames = {}
    exogenous_timetables = {}

    for sys in systems:
        states.extend([var for var in sys.states if var not in states])
        constants.update(
            {
                var: val
                for var, val in sys.constants.items()
                if var not in constants.keys()
            }
        )
        exogenous.extend([var for var in sys.exogenous if var not in exogenous])
        table_functions.update(
            {
                var: val
                for var, val in sys.table_functions.items()
                if var not in table_functions.keys()
            }
        )
        delays.update(
            {var: val for var, val in sys.delays.items() if var not in delays.keys()}
        )
        outputs.update(
            {var: val for var, val in sys.outputs.items() if var not in outputs.keys()}
        )
        initial_state.update(
            {
                var: val
                for var, val in sys.initial_state.items()
                if var not in initial_state.keys()
            }
        )
        names_to_fullnames.update(
            {
                var: val
                for var, val in sys.names_to_fullnames.items()
                if var not in names_to_fullnames.keys()
            }
        )
        exogenous_timetables.update(
            {
                var: val
                for var, val in sys.exogenous_timetables.items()
                if var not in exogenous_timetables.keys()
            }
        )

    true_exogenous = [
        var for var in exogenous if var not in list(outputs.keys()) + states
    ]
    true_exogenous_tt = {var: exogenous_timetables[var] for var in true_exogenous}

    return SystemDynamicsModel(
        states=states,
        constants=constants,
        exogenous=true_exogenous,
        table_functions=table_functions,
        delays=delays,
        outputs=outputs,
        initial_state=initial_state,
        names_to_fullnames=names_to_fullnames,
        exogenous_timetables=true_exogenous_tt,
    )


class SystemDynamicsModel:
    """System Dynamics model."""

    rates_suffix: str = "_rate"

    delays_suffix: str = "_delay"

    states: list[str]

    constants: list[str]

    exogenous: list[str]

    outputs: dict[str:Callable]

    delays: dict[str:Delay]

    names_to_fullnames: dict[str:str] | None

    state_sizes: dict[str:int]

    state_indexes: dict[str: ndarray]

    static_inputs: dict[str: Any]

    def __init__(
        self,
        states: list[str],
        constants: list[str],
        exogenous: list[str],
        delays: dict[str:Delay],
        outputs: dict[str:Callable],
        names_to_fullnames: dict[str:str] | None = None,
        state_sizes: dict[str:int] | None = None,
        # exogenous_timetables: dict[str:TableFunction] | None = None,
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
        self.static_inputs = {f"{d}_obj": obj for d, obj in self.delays.items()}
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

        for var in delays.keys():
            if var not in states:
                self.states.append(var)
                names_to_fullnames[
                    var
                ] = f"({delays[var].input_name}) {delays[var].order}-order delay"

        # Assert state rates are in outputs ...
        in_out = [f"{s}{self.rates_suffix}" for s in states]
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
            if var.removesuffix(self.rates_suffix) not in states:
                # No need to check for state_rate's
                if var not in names_to_fullnames:
                    raise RuntimeError(f"{var} is missing its fullname")
        self.names_to_fullnames = names_to_fullnames
        # Add rates to names to fullnames
        self.names_to_fullnames.update(
            **{
                f"{var}{self.rates_suffix}": f"d/dt ({names_to_fullnames[var]})"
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

    def add_static_inputs(self, static_inputs: dict[str: Any]):
        """Add static inputs to be fixed in the output computation."""
        self.static_inputs.update(**static_inputs)

    def make_output_sequence(self):
        """Set output computation sequence."""

        coupling_structure = MDOCouplingStructure(
            self.get_outputs_as_disciplines(False, False)
        )
        # print(coupling_structure.all_couplings)
        # if len(coupling_structure.all_couplings) != 0:
        #     raise RuntimeError("Coupling detected within the System RHS function.")
        sequence = coupling_structure.sequence
        self.output_sequence = [
            [tup[0].name for tup in tup_list] for tup_list in sequence
        ]

    def set_simulation_inputs(self, input_data: dict[str: DataType]):


    # def set_initial_state(self, states_initial):
    #     """Set initial states."""
    #     # Assert initial state has all states and correct lengths
    #     for s in self.states:
    #         if s not in states_initial:
    #             raise RuntimeError(f"{s} is a state and must be in initial state")
    #         if len(states_initial[s]) != len(self.state_indexes[s]):
    #             raise RuntimeError(f"{s} initial state has wrong size")
    #     self.initial_state = states_initial
    #
    # def set_exogenous_timetables(self, exogenous_timetables):
    #     """Set exogenous inputs as TableFunctions of time."""
    #     if any([e not in exogenous_timetables for e in self.exogenous]):
    #         raise RuntimeError("Exogenous variable missing timetable.")
    #     self.exogenous_timetables = exogenous_timetables

    def get_outputs_as_disciplines(
        self, discipline_fullnames=True, add_dummy_time_integration=True
    ):
        """Get list of all outputs as MDODiscipline's."""
        disciplines = []
        disciplines.extend(
            [
                AutoPyDiscipline(
                    py_func=jit(func),
                    py_jac=jit(jacfwd(func)),
                    name=self.names_to_fullnames[out] if discipline_fullnames else out,
                )
                for out, func in self.outputs.items()
            ]
        )
        if add_dummy_time_integration:
            disciplines.extend(
                create_disciplines_from_desc(
                    [
                        (
                            "STATES",
                            ["state rates"],
                            [s for s in self.states],
                        ),
                        (
                            "STATE RATES",
                            [f"{s}{self.rates_suffix}" for s in self.states],
                            ["states"],
                        ),
                    ]
                )
            )
        return disciplines

    def get_partials_as_disciplines(self, discipline_fullnames=True):
        """Get list of all outputs as MDODiscipline's."""
        disciplines = [
            AutoPyDiscipline(
                py_func=jit(func),
                py_jac=jit(jacfwd(func)),
                name=self.names_to_fullnames[out] if discipline_fullnames else out,
            )
            for out, func in self.partial_functions.items()
        ]

        return disciplines

    def make_output_sequence(self):
        """Set output computation sequence."""
        coupling_structure = MDOCouplingStructure(
            self.get_outputs_as_disciplines(False, False)
        )
        # print(coupling_structure.all_couplings)
        # if len(coupling_structure.all_couplings) != 0:
        #     raise RuntimeError("Coupling detected within the System RHS function.")
        sequence = coupling_structure.sequence
        self.output_sequence = [
            [tup[0].name for tup in tup_list] for tup_list in sequence
        ]

    def make_partial_functions(self):
        """Set outputs as partial functions fixing static args."""
        partial_functions = {}
        for out, func in self.outputs.items():
            # Fix all static args: table functions, delays, constants
            func_static_args = {}
            if out in self.table_functions:
                func_static_args[f"{out}_table"] = self.table_functions[out]
            elif out.removesuffix(self.rates_suffix) in self.delays:
                func_static_args[
                    f"{out.removesuffix(self.rates_suffix)}_obj"
                ] = self.delays[out.removesuffix(self.rates_suffix)]
            func_static_args.update(
                {
                    c: self.constants[c]
                    for c in self.constants
                    if c in getfullargspec(func)[0]
                }
            )
            # Make partial with static args fixed
            partial_functions[out] = partial(func, **func_static_args)
        self.partial_functions = partial_functions

    def rhs_as_array(
        self, time: ArrayType, state: ArrayType, exogenous: ArrayType | None = None
    ):
        """Right-hand side function."""
        if exogenous is None:
            exogenous = [
                tt.interpolate(time) for tt in self.exogenous_timetables.values()
            ]

        # Unpack states and exogenous and pack into input_data dict
        input_data = {"time": time}
        input_data.update({s: state[self.state_indexes[s]] for s in self.states})
        input_data.update(
            {e: exogenous[i] for i, e in enumerate(self.exogenous_timetables.keys())}
        )

        # Compute
        values = self._compute_all(input_data)

        # Pack state-rates
        state_rate = concatenate(
            [atleast_1d(values[f"{s}{self.rates_suffix}"]) for s in self.states]
        )
        return state_rate  # , values

    def rhs_values(
        self, time: ArrayType, state: ArrayType, exogenous: ArrayType | None = None
    ):
        """Right-hand side function."""
        if exogenous is None:
            exogenous = [
                tt.interpolate(time) for tt in self.exogenous_timetables.values()
            ]

        # Unpack states and exogenous and pack into input_data dict
        input_data = {"time": time}
        input_data.update({s: state[self.state_indexes[s]] for s in self.states})
        input_data.update(
            {e: exogenous[i] for i, e in enumerate(self.exogenous_timetables.keys())}
        )

        # Compute
        values = self._compute_all(input_data)

        return values

    # def solve(self, ):

    def _compute_all(self, input_data: dict[str:ArrayType]):
        """Right-hand side function."""
        values = input_data
        # Compute outputs according to .output_sequence
        for outs in self.output_sequence:
            for out in outs:
                values[out] = self.partial_functions[out](
                    **{
                        v: values[v]
                        for v in values
                        if v in getfullargspec(self.outputs[out])[0]
                    }
                )

        return values

    def euler_solve(self, time, y0):
        """Solve Euler."""
        curr_state = y0
