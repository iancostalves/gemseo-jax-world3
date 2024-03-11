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
from matplotlib.pyplot import close
from matplotlib.pyplot import savefig
from matplotlib.pyplot import subplots

from jax_sd.world3.world3 import World3
from jax_sd.world3.world3 import constants
from jax_sd.world3.world3 import initial_guess
from jax_sd.world3.world3 import initial_state
from jax_sd.world3.world3 import tables

# from jax.numpy import empty

from pyworld3.world3 import World3 as PyWorld3
import json

def main():
    configure_logger()

    if not os.path.isdir("./world3"):
        os.mkdir("./world3")
    time_initial = 1900.0
    time_final = 2100.0
    time_step = 1.0

    # Initialize model
    model = World3()

    # Set table and constants as static inputs and make output chain
    static_inputs = {}
    static_inputs.update({name: value for name, value in constants.items()})
    static_inputs.update({f"{name}_table": obj for name, obj in tables.items()})
    model.make_output_chain(
        static_inputs=static_inputs,
        plot_coupling_graph=False,
    )

    # Run simulation and store results
    results = model.run_simulation(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state=initial_state,
        initial_guess=initial_guess,
    )

    # Run pyworld3
    pyworld3 = PyWorld3()
    pyworld3.init_world3_constants()
    pyworld3.init_world3_variables()
    pyworld3.set_world3_table_functions()
    pyworld3.set_world3_delay_functions()
    pyworld3.run_world3()


    list_initial_states = ["al", "pal", "uil", "lfert", "cai_delay", "fr_delay","ic", "sc", "luf_delay", "ppol", "ppgr_delay", "p1", "p2", "p3", "p4", "le_delay", "iopc_delay3", "fcapc_delay", "hsapc_delay", "iopc_delay1", "nr"]
    index_2020 = results["time"].tolist().index(2020.0)
    
    initial_2020_dict = {} 

    for element in list_initial_states:
        if len(results[element][index_2020].tolist()) > 1:
              initial_2020_dict[element] = results[element][index_2020].tolist()
        else:
            initial_2020_dict[element] = results[element][index_2020].tolist()[0]

    with open("initial_2020_dict.json", "w") as f:
        json.dump(initial_2020_dict, f)

    for output_name in model.outputs.keys():
        if hasattr(pyworld3, output_name):
            fig, ax = subplots()
            ax.plot(
                results["time"],
                results[output_name],
                label="JAX-SD",
            )
            ax.plot(
                pyworld3.time,
                getattr(pyworld3, output_name),
                ":k",
                label="pyworld3",
            )
            ax.legend(loc="upper left")
            savefig(f"./world3/{output_name}.png")
            close(fig)


if __name__ == "__main__":
    main()