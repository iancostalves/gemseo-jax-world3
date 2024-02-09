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
"""Bathtub system and optimal simulation."""
import os

from gemseo import configure_logger
from gemseo import create_design_space
from gemseo import create_scenario
from gemseo.core.mdofunctions.mdo_function import MDOFunction
from numpy import array as np_array
from numpy import ones as np_ones

from jax import jit
from jax import vmap
from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array
from jax.numpy import atleast_1d
from jax.numpy import concatenate
from jax.numpy import power
from matplotlib.pyplot import close

from matplotlib.pyplot import savefig
from matplotlib.pyplot import subplots

from gemseo_jax.auto_jax_discipline import AutoJAXDiscipline
from gemseo_jax.jax_discipline import JAXDiscipline
from jax_sd.delay import Delay
from jax_sd.euler import EulerSolver
from jax_sd.system_dynamics_model import SystemDynamicsModel
from jax_sd.table_function import TableFunction
from jax_sd.table_function import interpolate_data
from jax_sd.utils import sigmoid_function

from bathtub_simulation import states as bathtub_states
from bathtub_simulation import constants as bathtub_constants
from bathtub_simulation import exogenous as bathtub_exogenous
from bathtub_simulation import delays as bathtub_delays
from bathtub_simulation import outputs as bathtub_outputs
from bathtub_simulation import names as bathtub_names
from bathtub_simulation import plot_bathtub_results


# Exogenous array from optimization variables
def exogenous_array(
    time_array,
    flow_control_points,
    temp_control_points,
    time_control_points,
    cubic=True,
):
    # Interpolate control points to find control inputs at each timestep
    flow = interpolate_data(time_array, time_control_points, flow_control_points, cubic)
    temp = interpolate_data(time_array, time_control_points, temp_control_points, cubic)
    # Concatenate into exogenous array
    exo = array([flow, temp]).T
    return exo


# Add an integrated objective function to the bathtub system
def compute_discomfort(
    temperature,
    volume,
    temperature_desired=40.0,
    volume_desired=50.0,
    volume_to_temperature_valuation=0.2,
):
    discomfort = power(temperature - temperature_desired, 2.0)\
              + volume_to_temperature_valuation * power(volume - volume_desired, 2.0)
    return discomfort


def compute_cumulative_discomfort_rate(discomfort):
    cumulative_discomfort_rate = discomfort
    return cumulative_discomfort_rate


states = bathtub_states
states.append("cumulative_discomfort")

constants = bathtub_constants
constants.extend([
    "temperature_desired",
    "volume_desired",
    "volume_to_temperature_valuation",
])

exogenous = bathtub_exogenous
delays = bathtub_delays

outputs = bathtub_outputs
outputs.update({
    "discomfort": compute_discomfort,
    "cumulative_discomfort_rate": compute_cumulative_discomfort_rate
})

names = bathtub_names
names.update({
    "cumulative_discomfort": "measure of time-integrated discomfort function",
    "temperature_desired": "desired bathtub temperature",
    "volume_desired": "desired bathtub volume",
    "volume_to_temperature_valuation":
        "volume to temperature ratio of square-error valuation on discomfort function",
    "discomfort": "weighted sum of square-error from bathtub state and desired state",
})


class BathtubObjective(SystemDynamicsModel):
    """Dummy Bathtub SystemDynamicsModel."""

    def __init__(self):
        super().__init__(
            states,
            constants,
            exogenous,
            delays,
            outputs,
            names,
        )


# Finally, make a JAXDiscipline to wrap model simulation from optimization variables
class SimulationDiscipline(JAXDiscipline):

    def __init__(
        self,
        time_initial,
        time_final,
        time_step,
        initial_state,
        static_inputs,
        time_control_points,
        objective="cumulative_discomfort",
        endpoint_constraint="spent_volume",
    ):
        self.__objective = objective
        self.__endpoint_contraint = endpoint_constraint
        self.__model = BathtubObjective()
        self.__model.make_output_chain(
            static_inputs=static_inputs,
            plot_coupling_graph=True,
        )
        self.__time_initial = time_initial
        self.__time_final = time_final
        self.__time_step = time_step
        self.__time_array = append(
            arange(time_initial, time_final, time_step),
            time_final
        )
        self.__initial_state = initial_state
        self.__time_control_points = time_control_points

        output_names = []
        output_names.extend(self.__model.outputs.keys())
        output_names.extend(self.__model.states)
        output_names.extend(["time", "objective", "endpoint_constraint"])
        super().__init__(
            function=self.simulation,
            input_names=["flow_control_points", "temp_control_points"],
            output_names=output_names,
            default_inputs={
                "flow_control_points": np_array([
                    0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0
                ]),
                "temp_control_points": np_array([
                    0.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0
                ]),
            },
        )

    def simulation(self, input_data):
        flow_control_points = input_data["flow_control_points"]
        temp_control_points = input_data["temp_control_points"]

        exo = exogenous_array(
            self.__time_array,
            flow_control_points,
            temp_control_points,
            self.__time_control_points,
            cubic=True,
        )

        # results = self.__model.run_simulation()
        solver = EulerSolver(
            jit(self.__model.rhs_as_array),
            self.__time_initial,
            self.__time_final,
            self.__time_step,
        )

        initial_state_concat = concatenate(
            [atleast_1d(self.__initial_state[s]) for s in self.__model.states]
        )
        final_state, all_states = solver.solve_ivp(initial_state_concat, exo)
        results = vmap(self.__model.compute_timestep)(
            solver.time_vector, all_states, exo
        )
        results["objective"] = 1e-4 * final_state[
            self.__model.state_indexes[self.__objective]
        ]
        results["endpoint_constraint"] = 1e-2 * final_state[
            self.__model.state_indexes[self.__endpoint_contraint]
        ]

        return results


def main():
    configure_logger()

    if not os.path.isdir("./bathtub_opt_constraint"):
        os.mkdir("./bathtub_opt_constraint")

    time_initial = 0.0
    time_final = 50.0
    time_step = 0.1
    static_inputs = {
        "outflow_coef": 0.1,
        "flow_time": 1.0,
        "temp_time": 15.0,
        "temperature_desired": 40.0,
        "volume_desired": 50.0,
        "volume_to_temperature_valuation": 0.2,
    }
    initial_state = {
        "temperature": array(0.0),
        "volume": array(100.0),
        "spent_volume": array(0.0),
        "flow_delay": array(0.0),
        "temp_delay": array([0.0, 0.0]),
        "cumulative_discomfort": array(0.0),
    }
    time_control_points = np_array([0.0, 2.0, 5.0, 9.0, 15.0, 22.0, 30.0, 40.0, 50.0])

    disc = SimulationDiscipline(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state=initial_state,
        static_inputs=static_inputs,
        time_control_points=time_control_points,
    )

    disc.add_differentiated_inputs()
    disc.add_differentiated_outputs(["objective", "endpoint_constraint"])
    print(disc._differentiated_inputs)
    print(disc._differentiated_outputs)
    disc.compile_jit(pre_run=True)

    design_space = create_design_space()
    design_space.add_variable(
        "flow_control_points",
        l_b=0.0*np_ones(time_control_points.shape),
        u_b=10.0*np_ones(time_control_points.shape),
        value=5.0*np_ones(time_control_points.shape),
        size=time_control_points.size,
    )
    design_space.add_variable(
        "temp_control_points",
        l_b=0.0 * np_ones(time_control_points.shape),
        u_b=100.0 * np_ones(time_control_points.shape),
        value=40.0 * np_ones(time_control_points.shape),
        size=time_control_points.size,
    )

    scenario = create_scenario(
        [disc], "MDF", "objective", design_space, grammar_type=disc.grammar_type
    )
    scenario.add_constraint(
        "endpoint_constraint",
        MDOFunction.ConstraintType.INEQ,
        value=1.5,
    )
    # scenario_params = {"max_iter": 100, "algo": "L-BFGS-B"}
    scenario_params = {"max_iter": 100, "algo": "NLOPT_SLSQP"}
    scenario.execute(input_data=scenario_params)
    scenario.post_process("OptHistoryView", save=True, show=False)

    # Plot optimal solution
    input_opt = {
        input_name: design_space.get_current_value([input_name])
        for input_name in disc.input_names
    }
    result_opt = disc.simulation(input_opt)
    plot_bathtub_results(result_opt, "./bathtub_opt_constraint")


if __name__ == "__main__":
    main()
