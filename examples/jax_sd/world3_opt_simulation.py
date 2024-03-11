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
from numpy import linspace, full

import json


from jax import jit
from jax import vmap
from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array
from jax.numpy import atleast_1d
from jax.numpy import concatenate
from jax.numpy import power
from jax.numpy import log
from jax.numpy import maximum
from jax.numpy import minimum
from jax.numpy.linalg import norm

from matplotlib import pyplot as plt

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

from scipy.interpolate import interp1d

# Tabulated functions for ecological footprint and human welfare index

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
    output_data=array([120.0, 600.0,1200.0, 1800.0, 2500.0, 3200.0]),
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
    "ei":table_ei,
    "gdpc":table_gdpc,
    "al":table_al,
})

constants.update({
    "ghup": 4e-9,
    "uil": 8.2e6,
})


# interpolation du tableau fsafc_control_points (d'abscisse time_control_points) en les points time_array
# cubic = False => linear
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

# interpolation cubic ou non tronquée en fonction de lower et upper bound
def truncated_exogenous_array(
    time_array,
    time_control_points,
    fsafc_control_points,
    cubic=True,
    lower_bound=None,
    upper_bound=None,
):

    interpolated_values = exogenous_array(time_array, time_control_points, fsafc_control_points, cubic)

    if lower_bound is not None:
        interpolated_values = maximum(interpolated_values, lower_bound)

    if upper_bound is not None:
        interpolated_values = minimum(interpolated_values, upper_bound)

    return interpolated_values


def compute_ef(al_table, time, uil, abl):
    """
    abl : Absorbtion Land in Gha
    al : Arable Land
    uil : Urban-Industrial Land

    p292-293 in LTG 30yr update
    """
    al = al_table.interpolate(time)
    ef = (al/1e9 + uil/1e9 + abl)/1.91

    return ef

def compute_hwi(lei_table, le, ei_table, gdpc, gdpi):
    """
    lei : life expectancy index
    ei : education index
    gdpi : GDP index
    """
    lei = lei_table.interpolate(le)
    ei = ei_table.interpolate(gdpc)
    hwi = -(lei + ei + gdpi)/3 # a minus is needed if used as objective function because GEMSEO minimize it
    return hwi

def compute_gdpc(gdpc_table, iopc):
    gdpc = gdpc_table.interpolate(iopc)
    return gdpc


def compute_abl(ppgr, ghup):
    abl = ppgr * ghup
    return abl


def compute_gdpi(gdpc):
    gdpi = (log(gdpc) - log(24)) / (log(9508) - log(24))
    return gdpi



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

        constants = world3.constants
        constants.extend(["ghup", "uil"])

        exogenous = world3.exogenous
        exogenous.append("fsafc")

        outputs = world3.outputs
        outputs.pop("fsafc")
        outputs.update({
            "ef": compute_ef,
            "hwi": compute_hwi,
            "abl": compute_abl,
            "gdpi": compute_gdpi,
            "gdpc":compute_gdpc,
        })

        names_to_fullnames = world3.names_to_fullnames
        names_to_fullnames.update({
            "ef": "ecological footprint",
            "hwi": "human welfare index",
            "abl": "absorption land (Gha)",
            "gdpi": "GDP index",
            "gdpc": "GDP per capita",
            "ghup": "Gha per unit of pollution"
        })
        super().__init__(
            states=world3.states,
            constants=constants,
            exogenous=exogenous,
            delays=world3.delays,
            outputs=outputs,
            names_to_fullnames=names_to_fullnames,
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
        objective,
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
            input_names=["fsafc_control_points"],
            output_names=output_names,
            default_inputs={
                "fsafc_control_points": np_ones(self.__time_control_points.shape) * 0.004,
            },
        )
    
    def simulation(self, input_data):
        fsafc_control_points = input_data["fsafc_control_points"]
        #print("Time control points:", self.__time_control_points)
        #print("fsafc control points", fsafc_control_points)

        exo = truncated_exogenous_array(
            self.__time_array,
            self.__time_control_points,
            fsafc_control_points,
            cubic=False
        )

        # results = self.__model.run_simulation(
        #     time_initial=self.__time_initial,
        #     time_final=self.__time_final,
        #     time_step=self.__time_step,
        #     initial_state=initial_state,
        #     initial_guess=initial_guess,
        # )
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
        objective = norm(results[self.__objective])
        results["objective"] = objective
        #print("RESULTS:", results)
        return results

def main():
    configure_logger()

    if not os.path.isdir("./world3_opt"):
        os.mkdir("./world3_opt")
    time_initial = 2020.0
    time_final = 2100.0
    time_step = 1.0
    objective_name = "ef"

    # Set table and constants as static inputs and make output chain
    static_inputs = {}
    static_inputs.update({name: value for name, value in constants.items()})
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})

    time_control_points = np_array([2020.0, 2030.0, 2040.0, 2050.0, 2060.0, 2070.0, 2080.0, 2090.0, 2100.0])

    with open('initial_2020_dict.json') as f:
        initial_2020_dict = json.load(f)


    disc = SimulationDiscipline(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
       # initial_state=initial_state,
        initial_state = initial_2020_dict,
        static_inputs=static_inputs,
        time_control_points=time_control_points,
        objective=objective_name
    )
    
    disc.add_differentiated_outputs(["objective"])
    # print(disc.default_inputs)
    # disc.compile_jit(pre_run=True)
    #
    design_space = create_design_space()
    design_space.add_variable(
        "fsafc_control_points",
        l_b=0.0*np_ones(time_control_points.shape),
        u_b=1.0*np_ones(time_control_points.shape),
        value=0.003*np_ones(time_control_points.shape),
        size=time_control_points.size,
    )
    scenario = create_scenario(
        [disc], "MDF", "objective", design_space, grammar_type=disc.grammar_type
    )
    scenario_params = {"max_iter": 100, "algo": "L-BFGS-B","algo_options" : {"xtol_rel" : 1e-4 , "ftol_rel" : 1e-6}}
    #scenario_params = {"max_iter": 100, "algo": "L-BFGS-B"}

    scenario.execute(input_data=scenario_params)

    # Plot optimal solution
    input_opt = {
        input_name: design_space.get_current_value([input_name])
        for input_name in disc.input_names
    }
    result_opt = disc.simulation(input_opt)

    plot_data = "fsafc"
    years = list(range(int(time_initial), int(time_final)+1))
    
    print(result_opt[plot_data])

    plt.plot(years, result_opt[plot_data], label=f"{plot_data}_opt")
    plt.xlabel("Années")
    plt.title(f"Fonction objectif: '{objective_name}'")
    plt.legend()
    plt.savefig(f"{plot_data}_opt_{objective_name}.png")

    return result_opt
    

if __name__ == "__main__":
    res = main()
    import pickle
    with open("file.pickle", "wb") as f:
        pickle.dump(res, f)

    plt.plot()
