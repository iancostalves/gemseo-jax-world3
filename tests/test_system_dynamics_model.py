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
"""Test functions for SystemDynamicsModel."""
from __future__ import annotations

from gemseo.algos.ode.ode_problem import ODEProblem
from gemseo.algos.ode.ode_solvers_factory import ODESolversFactory
from gemseo_world3.compatibility import array
from gemseo_world3.compatibility import divide
from gemseo_world3.compatibility import exp
from gemseo_world3.compatibility import jacfwd
from gemseo_world3.compatibility import jit
from gemseo_world3.compatibility import linspace
from gemseo_world3.ode.system_dynamics.delay import Delay
from gemseo_world3.ode.system_dynamics.delay import delay_1_rhs
from gemseo_world3.ode.system_dynamics.system_dynamics_model import SystemDynamicsModel
from gemseo_world3.ode.system_dynamics.table_function import TableFunction


def compute_s_delay1_rate(s_delay1, s, dtc):
    """Compute function s_delay1_rate variable."""
    s_delay1_rate = delay_1_rhs(s_delay1, s, dtc / 2)
    return s_delay1_rate


def compute_s_delay2_rate(s_delay2, s_delay1, dtc):
    """Compute function s_delay2_rate variable."""
    s_delay2_rate = delay_1_rhs(s_delay2, s_delay1, dtc / 2)
    return s_delay2_rate


def compute_d(s_delay2):
    """Compute functute_d variableion ."""
    d = s_delay2
    return d


def compute_t(e, t_table):
    """Compute functioe_t variablen ."""
    t = t_table.interpolate(e)
    return t


def compute_s_rate(t, d, c):
    """Compute function s_rate variable."""
    s_rate = c * (t - d)
    return s_rate


def sigmoid_timetable():
    """Create a timetable (TableFunction with time as input) of a sigmoid."""
    time = linspace(0.0, 10.0, 101)
    time_switch = 5.0
    # Sigmoid centered at mid time-span
    e = divide(exp(time - time_switch), 1 + exp(time - time_switch))
    return TableFunction(time, e, "time", "e")


class DummyAtomicDelayModel(SystemDynamicsModel):
    """Dummy SystemDynamicsModel."""

    def __init__(self):
        """Init."""
        states = ["s", "s_delay1", "s_delay2"]
        constants = {"c": 2.0, "dtc": 2.0}
        exogenous = ["e"]
        tables = {
            "t": TableFunction(
                input_data=array([0.0, 1.0]),
                output_data=array([0.0, 0.5]),
                input_name="e",
                output_name="t",
            )
        }
        delays = {}
        outputs = {
            "s_delay1_rate": compute_s_delay1_rate,
            "s_delay2_rate": compute_s_delay2_rate,
            "d": compute_d,
            "t": compute_t,
            "s_rate": compute_s_rate,
        }
        names = {
            "s": "state",
            "s_delay1": "state_1st_order_delay",
            "s_delay2": "state_2nd_order_delay",
            "c": "constant",
            "dtc": "delay_time_constant",
            "e": "exogenous",
            "t": "table",
            "d": "delay",
        }
        exogenous_timetables = {"e": sigmoid_timetable()}
        initial_state = {
            "s": array([0.0]),
            "s_delay1": array([0.0]),
            "s_delay2": array([0.0]),
        }

        super().__init__(
            states,
            constants,
            exogenous,
            tables,
            delays,
            outputs,
            initial_state,
            names,
            exogenous_timetables,
        )

    def rhs_as_array(self, time, state):
        """RHS."""
        # Unpack states
        s = state[0]
        s_delay1 = state[1]
        s_delay2 = state[2]

        # Interpolate exogenous timetables to find e at t=time
        e = self.exogenous_timetables["e"].interpolate(time)

        # Compute outputs in correct order
        s_delay1_rate = compute_s_delay1_rate(s_delay1, s, self.constants["dtc"])
        s_delay2_rate = compute_s_delay2_rate(s_delay2, s_delay1, self.constants["dtc"])
        d = compute_d(s_delay2)
        t = compute_t(e, self.table_functions["t"])
        s_rate = compute_s_rate(t, d, self.constants["c"])

        return array([s_rate, s_delay1_rate, s_delay2_rate])


def test_init_atomic_delay():
    """Test object initialization."""
    model = DummyAtomicDelayModel()
    assert isinstance(model, SystemDynamicsModel)
    assert all(var in model.states for var in ["s", "s_delay1", "s_delay2"])
    assert all(var in model.constants for var in ["c", "dtc"])
    assert "e" in model.exogenous
    assert "t" in model.table_functions
    assert all(
        var in model.outputs
        for var in ["s_delay1_rate", "s_delay2_rate", "s_rate", "t", "d"]
    )


def test_ode_problem_atomic_delay():
    """Test ODE execution with atomic delay."""
    model = DummyAtomicDelayModel()
    ode = ODEProblem(
        func=jit(model.rhs_as_array),
        jac=jit(jacfwd(model.rhs_as_array)),
        initial_state=array([0.0, 0.0, 0.0]),
        initial_time=0.0,
        final_time=10.0,
        time_vector=linspace(0.0, 10.0, 101),
    )
    ODESolversFactory().execute(problem=ode, algo_name="RK45", first_step=0.5)

    assert ode.result.state_vector is not None


def compute_s_delay_rate(s_delay, s, dtc, delay_obj):
    """Compute function s_delay_rate variable."""
    s_delay_rate = delay_obj.rhs_as_array(s_delay, s, dtc)
    return s_delay_rate


def compute_d_array(s_delay):
    """Compute function d_array variable."""
    d = s_delay[-1]
    return d


class DummyArrayDelayModel(SystemDynamicsModel):
    """Dummy SystemDynamicsModel."""

    def __init__(self):
        """Init."""
        states = ["s", "s_delay"]
        constants = {"c": 2.0, "dtc": 2.0}
        exogenous = ["e"]
        tables = {
            "t": TableFunction(
                input_data=array([0.0, 1.0]),
                output_data=array([0.0, 0.5]),
                input_name="e",
                output_name="t",
            )
        }
        delays = {"s_delay": Delay(order=2, input_name="s", output_name="d")}
        outputs = {
            "s_delay_rate": compute_s_delay_rate,
            "d": compute_d_array,
            "t": compute_t,
            "s_rate": compute_s_rate,
        }
        names = {
            "s": "state",
            "s_delay": "state_Nth_order_delay",
            "c": "constant",
            "dtc": "delay_time_constant",
            "e": "exogenous",
            "t": "table",
            "d": "delay",
        }
        exogenous_timetables = {"e": sigmoid_timetable()}
        initial_state = {"s": array([0.0]), "s_delay": array([0.0, 0.0])}

        super().__init__(
            states,
            constants,
            exogenous,
            tables,
            delays,
            outputs,
            initial_state,
            names,
            exogenous_timetables,
        )

    def rhs_as_array(self, time, state):
        """RHS."""
        # Unpack states
        s = state[0]
        s_delay = state[1:3]
        # Interpolate exogenous timetables to find e at t=time
        e = self.exogenous_timetables["e"].interpolate(time)
        # Compute outputs in correct order
        s_delay_rate = compute_s_delay_rate(
            s_delay, s, self.constants["dtc"], self.delays["s_delay"]
        )
        d = compute_d_array(s_delay)
        t = compute_t(e, self.table_functions["t"])
        s_rate = compute_s_rate(t, d, self.constants["c"])
        return array([s_rate, s_delay_rate[0], s_delay_rate[1]])


def test_init_array_delay():
    """Test object initialization."""
    model = DummyArrayDelayModel()
    assert isinstance(model, SystemDynamicsModel)
    assert all(var in model.states for var in ["s", "s_delay"])
    assert all(var in model.constants for var in ["c", "dtc"])
    assert "e" in model.exogenous
    assert "t" in model.table_functions
    assert "s_delay" in model.delays
    assert all(var in model.outputs for var in ["s_delay_rate", "s_rate", "t", "d"])


def test_ode_problem_array_delay():
    """Test ODE execution with atomic delay."""
    model = DummyArrayDelayModel()
    ode = ODEProblem(
        func=jit(model.rhs_as_array),
        jac=jit(jacfwd(model.rhs_as_array)),
        initial_state=array([0.0, 0.0, 0.0]),
        initial_time=0.0,
        final_time=10.0,
        time_vector=linspace(0.0, 10.0, 101),
    )
    ODESolversFactory().execute(problem=ode, algo_name="RK45", first_step=0.5)

    assert ode.result.state_vector is not None
