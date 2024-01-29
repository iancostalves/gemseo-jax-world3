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
"""GEMSEO Discipline of a JAX function.

The JAX function must take a dictionary with input_names as keys, and must return
outputs as a dictionary with output_names as keys.
"""
from __future__ import annotations

from copy import copy
from datetime import timedelta
from logging import getLogger
from timeit import default_timer
from typing import Callable
from typing import Iterable
from typing import Mapping
from typing import Sequence
from typing import Union

from gemseo.core.discipline import MDODiscipline
from jax import Array
from jax import jacfwd
from jax import jacrev
from jax import jit
from jax.numpy import atleast_2d
from numpy import atleast_1d
from numpy.typing import NDArray
from strenum import StrEnum

LOGGER = getLogger(__name__)
NumberLike = Union[float, NDArray, Array]
InputDataType = Mapping[str, NumberLike]


class JAXDiscipline(MDODiscipline):
    """GEMSEO Discipline of a JAX function."""

    class DifferentiationMethod(StrEnum):
        """A method to compute the Jacobian."""

        AUTO = "auto"
        FORWARD = "forward"
        REVERSE = "reverse"

    input_names: list[str]
    """The names of the inputs."""

    output_names: list[str]
    """The names of the outputs."""

    _f_call: Callable
    """The JAX function to compute the outputs from the inputs."""

    _jac_call: Callable
    """The JAX function to compute the jacobian from the inputs."""

    __sizes: dict[str, int]
    """The sizes of the input and output variables."""

    _differentiation_method: DifferentiationMethod
    """The method to use when computing the Jacobian (auto, forward, reverse)."""

    _differentiate_at_execution: bool
    """Whether to calculate the Jacobian at every execution."""

    def __init__(
        self,
        function: Callable,
        input_names: Sequence[str],
        output_names: Sequence[str],
        default_inputs: Mapping[str:NumberLike],
        differentiation_method: DifferentiationMethod = DifferentiationMethod.AUTO,
        differentiate_at_execution: bool = False,
        name: str | None = None,
    ) -> None:
        """Initialize the JAXDiscipline.

        Args:
            function: The JAX function to be wrapped.
            input_names: The names of the input variables.
            output_names: The names of the output variables.
            default_inputs: The default values of the input variables.
            differentiation_method: The method to compute the Jacobian.
            differentiate_at_execution: Whether to compute the Jacobian when executing
                the discipline.
        """  # noqa: D205, D212, D415, D417
        super().__init__(name, grammar_type=MDODiscipline.GrammarType.SIMPLE)
        self.input_names = list(input_names)
        self.output_names = list(output_names)
        self.input_grammar.update_from_names(input_names)
        self.output_grammar.update_from_names(output_names)
        self.default_inputs = {
            var: atleast_1d(val) for var, val in default_inputs.items()
        }
        self._differentiate_at_execution = differentiate_at_execution
        self._f_call = function
        self._differentiation_method = differentiation_method
        jac = self.__create_jacobian_function
        self._jac_call = jac(self._f_call)

        self.__sizes = {}
        self.__jac_shape = {}

    @property
    def __create_jacobian_function(self) -> Callable:
        """The JAX transformation to apply on _f_call."""
        if self._differentiation_method == self.DifferentiationMethod.AUTO:
            if len(self._differentiated_outputs) < len(self._differentiated_inputs):
                return jacrev
            return jacfwd
        if self._differentiation_method == self.DifferentiationMethod.FORWARD:
            return jacfwd
        return jacrev

    def add_differentiated_inputs(
        self,
        inputs: Iterable[str] | None = None,
    ) -> None:
        """
        Notes:
            The Jacobian is also filtered to view non-differentiated static.
        """  # noqa: D205, D212, D415
        old_differentiated_inputs = copy(self._differentiated_inputs)
        super().add_differentiated_inputs(inputs)
        refilter = any(
            [
                input_name not in old_differentiated_inputs
                for input_name in self._differentiated_inputs
            ]
        )
        if refilter:
            self._filter_jacobian()

    def add_differentiated_outputs(
        self,
        outputs: Iterable[str] | None = None,
    ) -> None:
        """
        Notes:
            The Jacobian is also filtered to view non-differentiated static.
        """  # noqa: D205, D212, D415
        old_differentiated_outputs = copy(self._differentiated_outputs)
        super().add_differentiated_outputs(outputs)
        refilter = any(
            [
                output_name not in old_differentiated_outputs
                for output_name in self._differentiated_outputs
            ]
        )
        if refilter:
            self._filter_jacobian()

    def _filter_jacobian(self) -> None:
        """Filter jacobian call."""
        f_call = self._f_call

        if (
            self._differentiated_inputs == self.input_names
            and self._differentiated_outputs == self.output_names
        ):
            jac_filtered = self.__create_jacobian_function(f_call)
        else:
            # Here we make a custom jacobian, which takes all inputs, but returns the
            # jac of diff inouts only
            def jac_filtered(
                input_data: dict[str, NumberLike]
            ) -> dict[str, dict[str, NumberLike]]:
                diff = {
                    var: val
                    for var, val in input_data.items()
                    if var in self._differentiated_inputs
                }
                non_diff = {
                    var: val
                    for var, val in input_data.items()
                    if var not in self._differentiated_inputs
                }

                # For that, we manually make a filtered function, which takes only diff
                # inputs, fill non-diff data from input_data and returns only diff outs
                # Doing so, statically fixes the non-diff data for the jacobian call
                # (jacobian uses a part of the entire computation graph), but the
                # input_data of the non-diff ins are updated at each _jac_call
                def f_filtered(
                    diff_ins: dict[str, NumberLike]
                ) -> dict[str, NumberLike]:
                    all_ins = {**diff_ins, **non_diff}
                    f_out = f_call(all_ins)
                    return {var: f_out[var] for var in self._differentiated_outputs}

                jac_func = self.__create_jacobian_function(f_filtered)
                return jac_func(diff)

        self._jac_call = jac_filtered

    def compile_jit(
        self,
        pre_run: bool = True,
    ) -> None:
        """Apply jit compilation over function and jacobian.

        Args:
            pre_run: boolean to trigger compilation pre-run
        """
        self._f_call = jit(self._f_call)
        self._jac_call = jit(self._jac_call)
        if pre_run:
            self._jit_pre_run()

    def _jit_pre_run(self) -> None:
        """Call jitted callables once to trigger compilation and log times."""
        # todo: fill sizes here instead of first run
        t0 = default_timer()
        self._f_call({var: self.default_inputs[var] for var in self.input_names})
        t1 = default_timer()
        self._jac_call({var: self.default_inputs[var] for var in self.input_names})
        t2 = default_timer()

        LOGGER.info(
            "*** %s function compilation (time: %s) ***",
            self.name,
            timedelta(seconds=t1 - t0),
        )
        LOGGER.info(
            "*** %s jacobian compilation (time: %s) ***",
            self.name,
            timedelta(seconds=t2 - t1),
        )

    def _run(self) -> None:
        f_out = self._f_call({var: self.local_data[var] for var in self.input_names})

        # Cast back into numpy
        self.store_local_data(
            **{var: atleast_1d(f_out[var]) for var in self.output_names}
        )

        # Sizes are filled at the first run
        if not self.__sizes:
            self.__sizes = {k: v.size for k, v in self.local_data.items()}
            self.__jac_shape = {
                out_name: {
                    in_name: (self.__sizes[out_name], self.__sizes[in_name])
                    for in_name in self._differentiated_inputs
                }
                for out_name in self._differentiated_outputs
            }

        # Compute jacobian at each _f_call if linearize at every run
        if self._differentiate_at_execution:
            self._compute_jacobian()

    def _compute_jacobian(
        self,
        inputs: Sequence[str] | None = None,
        outputs: Sequence[str] | None = None,
    ) -> None:
        jac_out = self._jac_call(
            {var: self.local_data[var] for var in self.input_names}
        )

        # Cast back into numpy 2d arrays:
        # Usually we expect jacobians as a matrix with as many rows as output dimension,
        # and as many columns as input dimension. However, as soon as one item in the
        # input-output pair is one-dimensional (a scalar) JAX returns a vector instead
        # of a matrix, if both are one-dimensional it simply returns a scalar.
        # Here we must go through the dict turning results into 2d arrays, except for
        # one-dimensional inputs, as the resulting vector must be further transposed
        # into a column matrix
        np_jac = {
            var_out: {
                var_in: atleast_2d(jac_array)
                if self.__sizes[var_in] > 1
                else atleast_2d(jac_array).T
                for var_in, jac_array in inner_dict.items()
            }
            for var_out, inner_dict in jac_out.items()
        }
        self.jac = np_jac
        self._is_linearized = True
