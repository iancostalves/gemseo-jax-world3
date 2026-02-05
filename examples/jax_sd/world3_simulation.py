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
import time

from gemseo import configure_logger
from jax import jacfwd
from jax import jacrev
from jax import jit
from jax import block_until_ready
from jax.numpy import ones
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


def main():
    configure_logger()

    if not os.path.isdir("./world3_cubic"):
        os.mkdir("./world3_cubic")
        os.mkdir("./world3_cubic/outputs")
        os.mkdir("./world3/outputs")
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

    # Run 1st step MDA
    # Note: this is done with GEMSEO, so its not JAX-able !
    initial_guess.update(initial_state)
    model.chain_1st_step.compile_jit(pre_run=False)
    results_1st_step = model.first_step_delays(
        initial_guess, time_initial,
        plot_residual_history=True, filepath="./world3_cubic",
    )
    initial_state.update(
        {
            delay: results_1st_step[delay_obj.input_name] * ones(
                delay_obj.order
            )
            for delay, delay_obj in model.delays.items()
        }
    )
    # todo differencier la 1er MDA

    # Run simulation and store results
    solve = model.run_simulation

    t_0 = time.time()
    block_until_ready(solve(time_initial, time_final, time_step, initial_state))
    t_1 = time.time()
    print("WITHOUT JIT COMPILATION")
    print("Execution time:", t_1 - t_0)

    jac_f = jacfwd(solve, argnums=3)
    t_0 = time.time()
    block_until_ready(jac_f(time_initial, time_final, time_step, initial_state))
    t_1 = time.time()
    print("Forward Jacobian time:", t_1 - t_0)

    jac_r = jacrev(solve, argnums=3)
    t_0 = time.time()
    block_until_ready(jac_r(time_initial, time_final, time_step, initial_state))
    t_1 = time.time()
    print("Reverse Jacobian time:", t_1 - t_0)
    print()

    initial_state_test = {name: 0.9 * value for name, value in initial_state.items()}

    solve = jit(model.run_simulation, static_argnums=[0, 1, 2])

    t_0 = time.time()
    block_until_ready(solve(time_initial, time_final, time_step, initial_state_test))
    t_1 = time.time()
    print("WITH JIT COMPILATION")
    print("Compilation and execution time:", t_1 - t_0)

    t_0 = time.time()
    res = block_until_ready(solve(time_initial, time_final, time_step, initial_state))
    t_1 = time.time()
    print("Execution time:", t_1 - t_0)

    jac_f = jit(jacfwd(model.run_simulation, argnums=3), static_argnums=[0, 1, 2])

    t_0 = time.time()
    block_until_ready(jac_f(time_initial, time_final, time_step, initial_state_test))
    t_1 = time.time()
    print("Forward Jacobian Comp + Exec time:", t_1 - t_0)
    t_0 = time.time()
    block_until_ready(jac_f(time_initial, time_final, time_step, initial_state))
    t_1 = time.time()
    print("Forward Jacobian Exec time:", t_1 - t_0)

    jac_r = jit(jacrev(model.run_simulation, argnums=3), static_argnums=[0, 1, 2])

    t_0 = time.time()
    block_until_ready(jac_r(time_initial, time_final, time_step, initial_state_test))
    t_1 = time.time()
    print("Reverse Jacobian Comp + Exec time:", t_1 - t_0)
    t_0 = time.time()
    block_until_ready(jac_r(time_initial, time_final, time_step, initial_state))
    t_1 = time.time()
    print("Reverse Jacobian Exec time:", t_1 - t_0)
    print()

    # Run pyworld3
    t_0 = time.time()
    pyworld3 = PyWorld3()
    pyworld3.init_world3_constants()
    pyworld3.init_world3_variables()
    pyworld3.set_world3_table_functions()
    pyworld3.set_world3_delay_functions()
    pyworld3.run_world3()
    t_1 = time.time()
    print("PyWorld3 initialization and execution time:", t_1 - t_0)

    for output_name in model.outputs.keys():
        if hasattr(pyworld3, output_name):
            fig, ax = subplots()
            ax.plot(
                res["time"],
                res[output_name],
                label="JAX-SD",
            )
            ax.plot(
                pyworld3.time,
                getattr(pyworld3, output_name),
                ":k",
                label="pyworld3",
            )
            ax.legend(loc="upper left")
            savefig(f"./world3_cubic/outputs/{output_name}.png")
            close(fig)


if __name__ == "__main__":
    main()