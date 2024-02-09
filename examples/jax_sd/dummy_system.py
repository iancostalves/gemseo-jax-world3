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
from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array
from jax.numpy import atleast_2d
from matplotlib.pyplot import savefig
from matplotlib.pyplot import subplots

from jax_sd.delay import Delay
from jax_sd.system_dynamics_model import SystemDynamicsModel
from jax_sd.table_function import TableFunction
from jax_sd.utils import sigmoid_function


def compute_t(e, t_table):
    """Compute functioe_t variablen ."""
    t = t_table.interpolate(e)
    return t


def compute_s_rate(t, d, c=2.0):
    """Compute function s_rate variable."""
    s_rate = c * (t - d)
    return s_rate


def compute_s_delay_rate(s_delay, s, s_delay_obj, dtc=2.0):
    """Compute function s_delay_rate variable."""
    s_delay_rate = s_delay_obj.rhs(s_delay, s, dtc)
    return s_delay_rate


def compute_d_array(s_delay):
    """Compute function d_array variable."""
    d = s_delay[-1]
    return d


class DummyModel(SystemDynamicsModel):
    """Dummy SystemDynamicsModel."""

    def __init__(self):
        """Init."""
        states = ["s", "s_delay"]
        constants = ["c", "dtc"]
        exogenous = ["e"]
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

        super().__init__(
            states,
            constants,
            exogenous,
            delays,
            outputs,
            names,
        )


def main():
    time_initial = 0.0
    time_final = 10.0
    time_step = 0.1

    # Initialize model
    model = DummyModel()

    # Set table and constants as static inputs and make output chain
    table = TableFunction(
        input_data=array([0.0, 1.0]),
        output_data=array([0.0, 0.5]),
        input_name="e",
        output_name="t",
    )
    model.make_output_chain(
        static_inputs={"dtc": 2.0, "c": 2.0, "t_table": table},
        plot_coupling_graph=True,
    )

    # Generate array of exogenous inputs
    def sigmoid_array():
        # time array has to contain time_final, so we make arrange and then append to it
        time = append(arange(time_initial, time_final, time_step), time_final)
        time_switch = 0.5 * time_final
        y = sigmoid_function(time - time_switch)
        return atleast_2d(y).T

    # Run simulation and store results
    results = model.run_simulation(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state={"s": array(0.0), "s_delay": array([0.0, 0.0])},
        exogenous_array=sigmoid_array(),
    )

    print(results)
    fig, ax = subplots()
    ax.plot(
        results["time"],
        results["s"],
        label="state",
    )
    ax.plot(
        results["time"],
        results["s_delay"],
        label="state delay",
    )
    ax.legend(loc="upper left")
    savefig("./dummy_system_states.png")


if __name__ == "__main__":
    main()
