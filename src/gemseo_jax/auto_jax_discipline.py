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
"""A discipline interfacing a JAX function."""
from __future__ import annotations

import ast
from inspect import getfullargspec
from inspect import getsource
from types import MappingProxyType
from typing import Any
from typing import Callable
from typing import Mapping

from gemseo_jax.jax_discipline import InputDataType
from gemseo_jax.jax_discipline import JAXDiscipline

DiffMethod = JAXDiscipline.DifferentiationMethod


class AutoJAXDiscipline(JAXDiscipline):
    """Automatically wrap a JAX function into a discipline."""

    _static_input_data: dict[str, Any]
    """The static arguments of the wrapped function."""

    def __init__(
        self,
        function: Callable,
        static_input_data: Mapping[str, Any] = MappingProxyType({}),
        differentiation_method: DiffMethod = DiffMethod.AUTO,
        differentiate_at_execution: bool = False,
        name: str | None = None,
    ) -> None:
        """
        Args:
            function: The JAX function.
            static_input_data: The arguments of ``function`` to keep static.
        """  # noqa: D205, D212, D415, D417
        if not callable(function):
            raise TypeError("The JAX function must be callable.")

        # Parse input names and defaults with inspect, then filter static_input_data
        input_names, output_names, default_inputs = AutoJAXDiscipline._parse_function(
            function
        )

        self._static_input_data = {
            input_name: input_value
            for input_name, input_value in static_input_data.items()
            if input_name in input_names
        }
        input_names = list(set(input_names) - set(self._static_input_data))
        default_inputs = {
            input_name: input_value
            for input_name, input_value in default_inputs.items()
            if input_name in input_names
        }

        def function_to_call(input_data: InputDataType) -> InputDataType:
            output_data = function(**input_data, **self._static_input_data)
            if len(output_names) == 1:
                return {output_names[0]: output_data}

            return {
                output_name: output_value
                for output_name, output_value in zip(output_names, output_data)
            }

        super().__init__(
            function=function_to_call,
            input_names=input_names,
            output_names=output_names,
            default_inputs=default_inputs,
            differentiation_method=differentiation_method,
            differentiate_at_execution=differentiate_at_execution,
            name=name,
        )

    @staticmethod
    def _parse_function(
        function: Callable,
    ) -> tuple[list[str], list[str], dict[str, Any]]:
        """Parse the inputs and outputs of a function.

        Args:
            function: The function of interest.

        Return:
            The input names, the output names and the default values of the input
            values.
        """
        input_names, _, _, defaults, _, _, _ = getfullargspec(function)
        if defaults is None:
            default_values = {}
        else:
            in_with_defaults = input_names[-len(defaults) :]
            default_values = {
                name: defaults[i] for i, name in enumerate(in_with_defaults)
            }

        output_names = []
        for node in ast.walk(ast.parse(getsource(function).strip())):
            if isinstance(node, ast.Return):
                value = node.value
                if isinstance(value, ast.Tuple):
                    temp_output_names = [elt.id for elt in value.elts]
                else:
                    temp_output_names = [value.id]

                if output_names and output_names != temp_output_names:
                    raise ValueError(
                        "Two return statements use different variable names; "
                        f"{output_names} and {temp_output_names}."
                    )
                else:
                    output_names = temp_output_names
        return input_names, output_names, default_values
