"""Dummy SystemDynamicsModel."""
from gemseo import generate_coupling_graph
from gemseo.algos.ode.ode_problem import ODEProblem
from gemseo.algos.ode.ode_solvers_factory import ODESolversFactory
from jax.numpy import array
from jax import jacfwd
from jax import jit
from jax.numpy import linspace
from matplotlib.pyplot import savefig
from matplotlib.pyplot import subplots

from jax_sd.delay import Delay
from jax_sd.system_dynamics_model import SystemDynamicsModel
from jax_sd.table_function import TableFunction


def compute_t(e, t_table):
    """Compute functioe_t variablen ."""
    t = t_table.interpolate(e)
    return t


def compute_s_rate(t, d, c):
    """Compute function s_rate variable."""
    s_rate = c * (t - d)
    return s_rate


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

def main():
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

    fig, ax = subplots()
    ax.plot(
        ode.time_vector,
        ode.result.state_vector[0],
        label="state",
    )
    ax.plot(
        ode.time_vector,
        ode.result.state_vector[1],
        label="state delay[0]",
    )
    ax.plot(
        ode.time_vector,
        ode.result.state_vector[2],
        label="state delay[1]",
    )
    ax.legend(loc="upper left")
    savefig("./dummy_sd_array_delay.png")

    generate_coupling_graph(
        model.get_outputs_as_disciplines(), "dummy_sd_array_delay_coupling_graph.png"
    )


if __name__ == "__main__":
    main()
