# Copyright 2023 ISAE-SUPAERO, https://www.isae-supaero.fr/en/
# Copyright 2023 IRT Saint Exupéry, https://www.irt-saintexupery.com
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
from __future__ import annotations

from typing import Callable
from typing import Mapping

from gemseo import configure_logger
from gemseo_jax.jax_discipline import JAXDiscipline
from gemseo_jax.jax_discipline import NumberLike
from jax.config import config
from numpy import array
from pytest import fixture

# Import this if prints are uncommented from test_jacobian_diff_inouts
# from jax import make_jaxpr

config.update("jax_enable_x64", True)


@fixture(scope="module")
def function() -> Callable[[Mapping[str, NumberLike]], Mapping[str, NumberLike]]:
    """A function computing linear combinations."""

    def my_function(input_data: Mapping[str, NumberLike]):
        """A function computing linear combinations.

        Args:
            input_data: The input data.

        Returns:
            The output data.
        """
        a = input_data["a"]
        b = input_data["b"]
        c = input_data["c"]
        d = input_data["d"]

        x = 2 * a + b - c * d
        y = a * b
        z = c * d
        return {"x": x, "y": y, "z": z}

    return my_function


@fixture(scope="module")
def input_names() -> list[str]:
    """The input names."""
    return ["a", "b", "c", "d"]


@fixture(scope="module")
def output_names() -> list[str]:
    """The output names."""
    return ["x", "y", "z"]


@fixture(scope="module")
def default_inputs() -> dict[str, float]:
    """The default input values."""
    return {"a": 0.0, "b": 1.0, "c": 2.0, "d": 3.0}


def test_init(function, input_names, output_names, default_inputs):
    """Test JAXDiscipline object initialization."""
    disc = JAXDiscipline(function, input_names, output_names, default_inputs)
    assert disc is not None
    assert all([var in disc.input_grammar.names for var in input_names])
    assert all([var in disc.output_grammar.names for var in output_names])
    assert all([val == disc.default_inputs[var] for var, val in default_inputs.items()])


def test_execution(function, input_names, output_names, default_inputs):
    """Test JAXDiscipline execution."""
    disc = JAXDiscipline(function, input_names, output_names, default_inputs)

    default_out = function(default_inputs)
    out = disc.execute()
    assert all([out[var] == default_out[var] for var in output_names])


def test_jacobian(function, input_names, output_names, default_inputs):
    """Test JAXDisipline jacobian computation."""
    disc = JAXDiscipline(function, input_names, output_names, default_inputs)

    disc.execute()
    assert disc.check_jacobian()


def test_execution_pre_run(function, input_names, output_names, default_inputs):
    """Test JAXDiscipline execution with pre-run compilation."""
    disc = JAXDiscipline(function, input_names, output_names, default_inputs)
    disc.compile_jit(pre_run=True)

    default_out = function(default_inputs)
    out = disc.execute()
    assert all([out[var] == default_out[var] for var in output_names])


def test_jacobian_diff_inouts(function, input_names, output_names, default_inputs):
    """Test JAXDiscipline execution."""
    configure_logger()
    disc = JAXDiscipline(function, input_names, output_names, default_inputs)
    disc.compile_jit()
    assert disc.check_jacobian()
    # print("JACOBIAN COMPUTATION GRAPH:")
    # print("before filtering: -------------------------------------------------------")
    # print(make_jaxpr(disc._jac_call)(default_inputs))

    disc.add_differentiated_inputs(["c", "d"])
    disc.add_differentiated_outputs(["z"])
    disc.compile_jit()
    # print()
    # print("after filtering: ------------------------------------------------------- ")
    # print(make_jaxpr(disc._jac_call)(default_inputs))
    assert disc.check_jacobian(inputs=["c", "d"], outputs=["z"])

    # Check at different point with jacobian filter
    assert disc.check_jacobian(
        input_data={
            "a": array([10.0]),
            "b": array([10.0]),
            "c": array([10.0]),
            "d": array([10.0]),
        },
        inputs=["c", "d"],
        outputs=["z"],
    )
