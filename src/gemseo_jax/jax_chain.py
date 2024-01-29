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
"""Module for executing a chain of JAXDiscipline's at once in JAX.

MDOCouplingStructure is used to get the correct sequence of function call, according to
dependencies among functions.

Note:
    If there is a coupling within disciplines,
    the resulting chain will be self coupled,
    i.e.,
    some variables are inputs and outputs to the chain
    and one chain execution corresponds to one fixed-point iteration.
"""
from __future__ import annotations

from typing import Sequence

from gemseo.core.coupling_structure import MDOCouplingStructure

from gemseo_jax.jax_discipline import JAXDiscipline
from gemseo_jax.jax_discipline import NumberLike

DiffMethod = JAXDiscipline.DifferentiationMethod


class JAXChain(JAXDiscipline):
    """Chain of JAX disciplines."""

    jax_disciplines: Sequence[JAXDiscipline]

    _sequence: list[list[tuple[JAXDiscipline]]]

    def __init__(
        self,
        disciplines: Sequence[JAXDiscipline],
        differentiation_method: DiffMethod = DiffMethod.AUTO,
        differentiate_at_execution: bool = False,
        name: str | None = None,
    ) -> None:
        """
        Args:
            disciplines: The JAX disciplines to create the chain over.
        """  # noqa: D205, D212, D415, D417
        self.jax_disciplines = disciplines

        # Create coupling structure and sequence of discipline calls
        coupling_structure = MDOCouplingStructure(disciplines)
        self._sequence = coupling_structure.sequence

        # Generate input and output names according to _output_sequence, this
        # adds coupling variables as inputs (as they may be required before computation)
        input_names = []
        output_names = []
        for mdas_at_priority in self._sequence:
            for mda_at_mdas in mdas_at_priority:
                for disc in mda_at_mdas:
                    input_names.extend(
                        [var for var in disc.input_names if var not in output_names]
                    )
                    output_names.extend(disc.output_names)

        default_inputs = {}
        for discipline in disciplines:
            default_inputs.update(
                **{
                    input_name: input_value
                    for input_name, input_value in discipline.default_inputs.items()
                    if input_name in input_names
                }
            )

        super().__init__(
            function=self.compute_all,
            input_names=input_names,
            output_names=output_names,
            default_inputs=default_inputs,
            differentiation_method=differentiation_method,
            differentiate_at_execution=differentiate_at_execution,
            name=name,
        )

    def compute_all(self, input_data: dict[str, NumberLike]) -> dict[str, NumberLike]:
        """Evaluate all functions in the correct sequence.

        Args:
            input_data: The input names and input_data.

        Return:
            The output data.
        """
        output_data = {}
        for mdas_at_priority in self._sequence:
            for mda_at_mdas in mdas_at_priority:
                for disc in mda_at_mdas:
                    disc_outputs = disc._f_call(
                        {
                            input_name: {**input_data, **output_data}[input_name]
                            for input_name in disc.input_names
                        }
                    )
                    output_data.update(disc_outputs)

        return output_data
