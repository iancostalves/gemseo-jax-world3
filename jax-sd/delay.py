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
r"""Nth order linear information delay as an ODE problem.

The 1st order information delay is defined as:

.. math::

    \frac{d}{dt}y = \frac{x - y}{\tau}

where :math:`x = x(t)` is the original information or input, :math:`y = y(t)` is the
delayed information or output, and :math:`\tau` is the specific time constant.

The 2nd order information delay is defined as the application of two sequential 1st
order delays:

.. math::

    \frac{d}{dt}y = \frac{x - y}{\tau} \\
    \frac{d}{dt}z = \frac{y - z}{\tau}

here :math:`z = z(t)` is the output to the 2nd order delay.

The Nth order delay is then generalized as:

.. math::

    \frac{d}{dt}y_0 = \frac{x - y_0}{\tau}  \\
    \frac{d}{dt}y_i = \frac{y_{i-1} - y{i}}{\tau}, for i=1, ..., N-1

Another way to write the problem is with the state-space notation:

.. math::

    \frac{d}{dt}Y = A Y + B X \\ \frac{d}{dt}\begin{pmatrix} y_0 \\ y_1 \\ ... \\
    y_{N-1} \end{pmatrix} = \frac{1}{\tau} \begin{pmatrix} -1 & 0 & ... & 0 \\ 1 & -1 &
    ... & 0 \\ ...\\ 0 & ... & 1 & -1 \end{pmatrix}
    \begin{pmatrix} y_0 \\ y_1 \\ ... \\ y_{N-1} \end{pmatrix} + \frac{1}{\tau}
    \begin{pmatrix} 1 \\ 0 \\ ... \\ 0 \end{pmatrix} X
"""
from __future__ import annotations

from typing import Callable

from gemseo_world3.compatibility import ArrayType
from gemseo_world3.compatibility import atleast_2d
from gemseo_world3.compatibility import eye
from gemseo_world3.compatibility import jit
from gemseo_world3.compatibility import matmul
from gemseo_world3.compatibility import partial
from gemseo_world3.compatibility import reshape
from gemseo_world3.compatibility import transpose


def delay_1_rhs(delay_state, input_value, time_constant):
    """Right-hand side function of a 1st order delay."""
    delay_rate = (input_value - delay_state) / time_constant
    return delay_rate


def state_space_rhs(
    state: ArrayType,
    input_value: ArrayType,
    delay_time: float,
    state_space_a: ArrayType,
    state_space_b: ArrayType,
):
    """Right-hand side function of a Nth order delay with state space matrix."""
    state_matrix = transpose(atleast_2d(state))
    input_matrix = transpose(atleast_2d(input_value))
    order = len(state_space_a)

    delay_rate_matrix = (
        (matmul(state_space_a, state_matrix) + matmul(state_space_b, input_matrix))
        * order
        / delay_time
    )
    delay_rates = reshape(transpose(delay_rate_matrix), state.shape)

    return delay_rates


class Delay:
    """Delay problem as a class."""

    input_name: str

    output_name: str

    order: int

    state_space_a_matrix: ArrayType

    state_space_b_matrix: ArrayType

    rhs: Callable

    def __init__(
        self,
        order: int,
        input_name: str | None = None,
        output_name: str | None = None,
    ):
        """Initialize Delay object."""
        self.input_name = input_name
        self.output_name = output_name
        self.order = order
        self.state_space_a_matrix = eye(order, k=-1) - eye(order)
        self.state_space_b_matrix = eye(order, M=1)
        self.rhs = jit(
            partial(
                state_space_rhs,
                state_space_a=self.state_space_a_matrix,
                state_space_b=self.state_space_b_matrix,
            )
        )
