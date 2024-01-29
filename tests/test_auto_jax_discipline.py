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

import pytest
from gemseo_jax.auto_jax_discipline import AutoJAXDiscipline
from jax import config
from jax.numpy import array
from jax.numpy import power
from jax.numpy import sum
from numpy import array as np_array
from numpy import atleast_1d
from pytest import fixture

config.update("jax_enable_x64", True)


def func(  # noqa: D103
    a: float, b: float = 1.0, c: float = 2.0, d: float = 3.0
) -> tuple[float, float, float]:
    x = 2 * a + b - c * d
    y = a * b
    z = c * d
    return x, y, z


@fixture(scope="module")
def get_func():
    """The function."""
    return func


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


def test_init(input_names, output_names, default_inputs):
    """Test initialization."""
    disc = AutoJAXDiscipline(func)
    assert disc is not None
    assert all([var in disc.input_grammar.names for var in input_names])
    assert all([var in disc.output_grammar.names for var in output_names])
    assert all([val == default_inputs[var] for var, val in disc.default_inputs.items()])


def test_execution(input_names, output_names, default_inputs):
    """Test execution."""
    default_out = func(**default_inputs)
    disc = AutoJAXDiscipline(func)
    out = disc.execute({var: atleast_1d(val) for var, val in default_inputs.items()})
    assert all([out[var] == default_out[i] for i, var in enumerate(output_names)])


def test_jacobian(input_names, output_names, default_inputs):
    """Test jacobian matrix."""
    disc = AutoJAXDiscipline(func)
    disc.execute({"a": atleast_1d(0.0)})
    assert disc.check_jacobian({"a": atleast_1d(0.0)})


def test_static_args(input_names, output_names, default_inputs):
    """Test fixing static args."""
    static_args = {"b": 1.0, "c": 2.0}
    disc = AutoJAXDiscipline(func, static_input_data=static_args)
    assert all([var not in disc.input_grammar.names for var in static_args.keys()])

    default_out = func(**default_inputs)
    out = disc.execute({"a": atleast_1d(0.0)})
    assert all([out[var] == default_out[i] for i, var in enumerate(output_names)])


class PolyCalculator:  # noqa: D101
    coeffs: list[float]

    def __init__(self, coeffs: list[float]):  # noqa: D107
        self.coeffs = coeffs

    def compute_poly(self, x: float):  # noqa: D102, D103
        terms = array([c * power(x, i) for i, c in enumerate(self.coeffs)])
        return sum(terms)


def func_from_obj(x, poly_calculator):  # noqa: D103
    y = poly_calculator.compute_poly(x)
    return y


@pytest.mark.parametrize(
    "coefficients, expected", [([0.0, 0.0, 1.0], 4.0), ([0.0, 0.0, 0.0, 1.0], 8.0)]
)
def test_static_obj(coefficients, expected):
    """Test fixing objects as static args."""
    discipline = AutoJAXDiscipline(
        function=func_from_obj,
        static_input_data={
            "poly_calculator": PolyCalculator(coefficients),
            "dummy_arg": None,
        },
    )

    assert "poly_calculator" not in discipline.input_names
    assert "poly_calculator" not in discipline.default_inputs
    assert "poly_calculator" in discipline._static_input_data

    assert "dummy_arg" not in discipline.input_names
    assert "dummy_arg" not in discipline.default_inputs
    assert "dummy_arg" not in discipline._static_input_data

    input_data = {"x": np_array([2.0])}
    output_data = discipline.execute(input_data)
    assert output_data["y"][0] == expected
    assert discipline.check_jacobian(input_data=input_data, threshold=1e-7)
