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

from jax.numpy import append
from jax.numpy import arange
from jax.numpy import array
from jax.numpy import concatenate
from jax.numpy import ones
from matplotlib.pyplot import close

from matplotlib.pyplot import savefig
from matplotlib.pyplot import subplots

from jax_sd.delay import Delay
from jax_sd.system_dynamics_model import SystemDynamicsModel
from jax_sd.table_function import TableFunction
from jax_sd.utils import sigmoid_function


# Volume dynamics : filling/emptying of water in the bathtub
def compute_flow_in(flow_delay):
    flow_in = flow_delay
    return flow_in


def compute_flow_out(volume, outflow_coef=0.1):
    # Share of volume that leaves the bathtub at each given second
    flow_out = volume * outflow_coef
    return flow_out


def compute_volume_rate(flow_in, flow_out):
    volume_rate = flow_in - flow_out
    return volume_rate


def compute_spent_volume_rate(flow_in):
    spent_volume_rate = flow_in
    return spent_volume_rate


# Temperature dynamics : warming/cooling of the water in bathtub
def compute_temp_in(temp_delay):
    temp_in = temp_delay[-1]
    return temp_in


def compute_temp_out(temperature):
    temp_out = temperature
    return temp_out


def compute_heat_flow(flow_in, flow_out, temp_in, temp_out, temperature):
    heat_flow = flow_in * (temp_in - temperature) - flow_out * (temp_out - temperature)
    return heat_flow


def compute_temperature_rate(heat_flow, volume):
    temperature_rate = heat_flow / volume
    return temperature_rate


# Delay dynamics
def compute_flow_delay_rate(flow_delay, flow_control, flow_delay_obj, flow_time):
    flow_delay_rate = flow_delay_obj.rhs(flow_delay, flow_control, flow_time)
    return flow_delay_rate


def compute_temp_delay_rate(temp_delay, temp_control, temp_delay_obj, temp_time):
    temp_delay_rate = temp_delay_obj.rhs(temp_delay, temp_control, temp_time)
    return temp_delay_rate


states = ["temperature", "volume", "spent_volume"]
constants = ["outflow_coef", "flow_time", "temp_time"]
exogenous = ["flow_control", "temp_control"]
delays = {
    "flow_delay": Delay(
        order=1, input_name="flow_control", output_name="flow_in"
    ),
    "temp_delay": Delay(
        order=2, input_name="temp_control", output_name="temp_in"
    ),
}
outputs = {
    "flow_in": compute_flow_in,
    "flow_out": compute_flow_out,
    "volume_rate": compute_volume_rate,
    "spent_volume_rate": compute_spent_volume_rate,
    "temp_in": compute_temp_in,
    "temp_out": compute_temp_out,
    "heat_flow": compute_heat_flow,
    "temperature_rate": compute_temperature_rate,
    "flow_delay_rate": compute_flow_delay_rate,
    "temp_delay_rate": compute_temp_delay_rate,
}
names = {
    "temperature": "Water Temperature (°C)",
    "volume": "Water Volume (L)",
    "spent_volume": "Total spent inflow volume (L)",
    "outflow_coef": "Volume to outflow coefficient (1/s)",
    "flow_time": "Flow control delay time (s)",
    "temp_time": "Temperature control delay time (s)",
    "flow_control": "Flow control (L/s)",
    "temp_control": "Temperature control (°C)",
    "flow_in": "Inflow (L/s)",
    "flow_out": "Outflow (L/s)",
    "temp_in": "Inflow Temperature (°C)",
    "temp_out": "Outflow Temperature (°C)",
    "heat_flow": "Water heat flow (°C L)",
}


class BathtubModel(SystemDynamicsModel):
    """Dummy Bathtub SystemDynamicsModel."""

    def __init__(self):
        """Init."""

        super().__init__(
            states,
            constants,
            exogenous,
            delays,
            outputs,
            names,
        )


def exogenous_array(time_array, flow_ref=5.0, temp_ref=40.0, time_switch=20.0):
    # A sigmoid from 0 to 1 switching at 1.0
    sigmoid = sigmoid_function(time_array - time_switch)
    # The exogenous array
    flow = flow_ref * sigmoid
    temp = temp_ref * sigmoid
    exo = array([flow, temp]).T
    return exo


def plot_bathtub_results(results, folder="./bathtub"):
    fig, axes = subplots(nrows=3, ncols=1)
    axes[0].plot(
        results["time"],
        results["flow_control"],
        "b--",
        label="inflow control",
    )
    axes[0].plot(
        results["time"],
        results["flow_in"],
        "b",
        label="inflow",
    )
    axes[0].plot(
        results["time"],
        results["flow_out"],
        "r",
        label="outflow",
    )
    axes[0].legend(loc="best")
    axes[0].set_ylabel("Water flow [L/s]")

    axes[1].plot(
        results["time"],
        results["volume"],
        "k",
        label="bathtub",
    )
    axes[1].plot(
        results["time"],
        results["spent_volume"],
        "b--",
        label="total spent",
    )
    axes[1].legend(loc="best")
    axes[1].set_ylabel("Water volume [L]")

    axes[2].plot(
        results["time"],
        results["temp_control"],
        "b--",
        label="control",
    )
    axes[2].plot(
        results["time"],
        results["temp_in"],
        "b",
        label="inflow",
    )
    axes[2].plot(
        results["time"],
        results["temperature"],
        "k",
        label="bathtub",
    )
    axes[2].legend(loc="best")
    axes[2].set_ylabel("Temperature [°C]")
    axes[2].set_xlabel("Time [s]")

    savefig(f"{folder}/results.png")
    close(fig)


def main():
    if not os.path.isdir("./bathtub"):
        os.mkdir("./bathtub")

    time_initial = 0.0
    time_final = 50.0
    time_step = 0.1

    # Initialize model
    model = BathtubModel()

    # Set table and constants as static inputs and make output chain
    model.make_output_chain(
        static_inputs={"outflow_coef": 0.1, "flow_time": 1.0, "temp_time": 5.0},
        plot_coupling_graph=True,
    )

    # Run simulation and store results
    time_array = append(arange(time_initial, time_final, time_step), time_final)
    results = model.run_simulation(
        time_initial=time_initial,
        time_final=time_final,
        time_step=time_step,
        initial_state={
            "temperature": array(0.0),
            "volume": array(100.0),
            "spent_volume": array(0.0),
            "flow_delay": array(0.0),
            "temp_delay": array([0.0, 0.0]),
        },
        exogenous_array=exogenous_array(
            time_array, flow_ref=5.0, temp_ref=40.0, time_switch=20.0
        ),
    )

    plot_bathtub_results(results)


if __name__ == "__main__":
    main()
