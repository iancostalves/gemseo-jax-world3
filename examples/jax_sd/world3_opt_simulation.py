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
"""World3 system and optimal simulation."""

import os

from gemseo import configure_logger
from gemseo import create_design_space
from gemseo import create_scenario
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

from jax_sd.system_dynamics_model import merge_systems
from jax_sd.system_dynamics_model import SystemDynamicsModel

from jax_sd.world3.agriculture import Agriculture, tables as agr_tables, constants as agr_constants, initial_state as agr_initial_state
from jax_sd.world3.capital import Capital, tables as cap_tables, constants as cap_constants, initial_state as cap_initial_state
from jax_sd.world3.pollution import Pollution, tables as pol_tables, constants as pol_constants, initial_state as pol_initial_state
from jax_sd.world3.population import Population, tables as pop_tables, constants as pop_constants, initial_state as pop_initial_state
from jax_sd.world3.resource import Resource, tables as res_tables, constants as res_constants, initial_state as res_initial_state

from jax_sd.world3.world3 import constants
from jax_sd.world3.world3 import initial_guess
from jax_sd.world3.world3 import initial_state
from jax_sd.world3.world3 import tables


def exogenous_array(
    time_array,
    time_control_points,
    fsafc_control_points,
    cubic=True,
):
    # Interpolate control points to find control inputs at each timestep
    fsafc = interpolate_data(time_array, time_control_points, fsafc_control_points, cubic)
    # Concatenate into exogenous array
    exo = array([fsafc]).T
    return exo

# Définir la fonction objectif

def compute_ef():
    pass

def compute_hwi():
    pass

# Ajouter la fonction objectif à state

# Ajouter des valeurs aux différents paramètres de world3

class World3Objective(SystemDynamicsModel):
    """World3 model as a SystemDynamicsModel.

    Made from the merge of sectors: Agriculture, Capital, Pollution, Population, and
    Resource.
    """

    def __init__(self):
        """Initialize World3 SystemDynamicsModel object."""
        world3 = merge_systems(
            [Agriculture(), Capital(), Pollution(), Population(), Resource()]
        )
        exogenous = world3.exogenous
        exogenous.append("fsafc")

        outputs = world3.outputs
        outputs.pop("fsafc")
        outputs.update({
            "ef": compute_ef,
            "hwi": compute_hwi,
        })
        super().__init__(
            states=world3.states,
            constants=world3.constants,
            exogenous=exogenous,
            delays=world3.delays,
            outputs=outputs,
            names_to_fullnames=world3.names_to_fullnames,
        )

# TODO: adapt it 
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
        objective="ef",
    ):
        self.__objective = objective

        self.__model = World3Objective()
        self.__model.make_output_chain(
            static_inputs=static_inputs,
            plot_coupling_graph=False,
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
        output_names.extend(["time", "objective"])
        super().__init__(
            function=self.simulation,
            # TODO: change it
            input_names=["fsafc_control_points"], # Change here
            output_names=output_names,
            # TODO: change it
            default_inputs={
                "fsafc_control_points": np_array([
                    0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0 # Change here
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
        state = solver.solve_ivp(initial_state_concat, exo)
        results = vmap(self.__model.compute_timestep)(
            solver.time_vector, state, exo
        )
        objective = results[self.__objective][-1]
        results["objective"] = objective

        return results

def main():
    configure_logger()

    if not os.path.isdir("./world3_opt"):
        os.mkdir("./world3_opt")
    time_initial = 2020.0
    time_final = 2100.0
    time_step = 1.0

    # TODO: changements static_inputs et initial_state ?
        # Set table and constants as static inputs and make output chain
    static_inputs = {}
    static_inputs.update({name: value for name, value in constants.items()})
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})

    time_control_points = np_array([]) # TODO: fill

    disc = SimulationDiscipline(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state=initial_state,
        static_inputs=static_inputs,
        time_control_points=time_control_points,
    )
    
    disc.add_differentiated_outputs(["objective"])
    # print(disc.default_inputs)
    # disc.compile_jit(pre_run=True)
    #
    design_space = create_design_space()
    design_space.add_variable( # TODO: Change variables to optimise
        "flow_control_points",
        l_b=0.0*np_ones(time_control_points.shape),
        u_b=10.0*np_ones(time_control_points.shape),
        value=5.0*np_ones(time_control_points.shape),
        size=time_control_points.size,
    )
    scenario = create_scenario(
        [disc], "MDF", "objective", design_space, grammar_type=disc.grammar_type
    )
    scenario_params = {"max_iter": 100, "algo": "L-BFGS-B"}
    scenario.execute(input_data=scenario_params)

    # Plot optimal solution
    input_opt = {
        input_name: design_space.get_current_value([input_name])
        for input_name in disc.input_names
    }
    result_opt = disc.simulation(input_opt)
    # plot_world3_results(result_opt, "./world3_opt")
    

if __name__ == "__main__":
    main()