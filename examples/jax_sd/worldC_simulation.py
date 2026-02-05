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
"""Dummy SystemDynamicsModel simulation."""
import os

from gemseo import configure_logger
from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array

from jax.numpy import linspace

from jax_sd.table_function import interpolate_data
from jax_sd.world_c.world_c import WorldC, constants, tables, initial_state

from pyworld3.world3 import World3 as PyWorld3

from matplotlib.pyplot import close
from matplotlib.pyplot import savefig
from matplotlib.pyplot import subplots


def main():
    configure_logger()

    if not os.path.isdir("./worldC"):
        os.mkdir("./worldC")
    time_initial = 2020.0
    time_final = 2100.0
    time_step = 0.5

    # Initialize model
    model = WorldC()

    def exogenous_array():
        time = append(arange(time_initial, time_final, time_step), time_final)
        dice_exo_data = {
            "emission_control": [
                0.0500,
                0.0546,
                0.0581,
                0.0618,
                0.0658,
                0.0701,
                0.0746,
                0.0772,
                0.0798,
                0.0826,
                0.0855,
                0.0885,
                0.0916,
                0.0947,
                0.0980,
                0.1014,
                0.1050,
            ],
            "emission_intensity": [
                0.2914,
                0.2703,
                0.2515,
                0.2347,
                0.2197,
                0.2061,
                0.1939,
                0.1828,
                0.1728,
                0.1637,
                0.1554,
                0.1479,
                0.1409,
                0.1346,
                0.1288,
                0.1235,
                0.1185,
            ],
            "ext_forcing": [
                -0.054,
                -0.034,
                -0.014,
                0.006,
                0.026,
                0.046,
                0.066,
                0.086,
                0.106,
                0.125,
                0.145,
                0.165,
                0.185,
                0.205,
                0.225,
                0.245,
                0.265,
            ],
            "non_ghg_forcing": [
                0.518,
                0.536,
                0.555,
                0.574,
                0.592,
                0.611,
                0.630,
                0.649,
                0.668,
                0.687,
                0.706,
                0.725,
                0.744,
                0.763,
                0.782,
                0.801,
                0.820,
            ],
        }

        time_data = linspace(
            time[0], time[-1], len(dice_exo_data["emission_control"])
        )
        exo_list = [
            interpolate_data(time, time_data, array(dice_exo_data[name]), cubic=True)
            for name in model.exogenous
        ]
        return array(exo_list)

    # Set table and constants as static inputs and make output chain
    static_inputs = {}
    static_inputs.update({name: value for name, value in constants.items()})
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})
    model.make_output_chain(
        static_inputs=static_inputs,
        plot_coupling_graph=True,
    )

    # Run simulation and store results
    # NOTE: Enabling the following call to `model.run_simulation` currently leads
    # to NaN values from the second timestep onward. This is a known limitation
    # of the current WorldC configuration (likely pending proper GDP/IO coupling),
    # so the example keeps the simulation call commented out until the model is
    # numerically stabilized.
    # results = model.run_simulation(
    #     time_initial=time_initial,
    #     time_final=time_final,
    #     time_step=time_step,
    #     initial_state=initial_state,
    #     exogenous_array=exogenous_array()
    # )
    #
    # # Run pyworld3
    # pyworld3 = PyWorld3()
    # pyworld3.init_world3_constants()
    # pyworld3.init_world3_variables()
    # pyworld3.set_world3_table_functions()
    # pyworld3.set_world3_delay_functions()
    # pyworld3.run_world3()
    #
    # for output_name in model.outputs.keys():
    #     fig, ax = subplots()
    #     ax.plot(
    #         results["time"],
    #         results[output_name],
    #         label="JAX-SD",
    #     )
    #     if hasattr(pyworld3, output_name):
    #         ax.plot(
    #             pyworld3.time,
    #             getattr(pyworld3, output_name),
    #             ":k",
    #             label="pyworld3",
    #         )
    #         ax.legend(loc="upper left")
    #     savefig(f"./worldC/{output_name}.png")
    #     close(fig)


if __name__ == "__main__":
    main()
