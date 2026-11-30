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
"""Table function."""
from __future__ import annotations

from typing import Callable
from typing import Sequence

from jax.tree_util import Partial
from jax.numpy import array
from jax.numpy import interp

from jax_sd.types import ArrayType


def interpolate_data(x, x_data, y_data):
    """Linearly interpolate *y_data* at query point *x*.

    Uses :func:`jax.numpy.interp`, which clamps ``x`` to the range
    ``[x_data[0], x_data[-1]]`` when ``x`` lies outside the data domain
    (i.e. no extrapolation).

    Parameters
    ----------
    x : float
        Query point.
    x_data : array
        Sorted knot positions.
    y_data : array
        Knot values (same length as *x_data*).

    Returns
    -------
    float
        Linearly interpolated value.
    """
    return interp(x, x_data, y_data)


class TableFunction:
    """TableFunction class."""

    input_name: str

    output_name: str

    input_data: ArrayType

    output_data: ArrayType

    interpolate: Callable

    def __init__(
        self,
        input_data: ArrayType | Sequence[float],
        output_data: ArrayType | Sequence[float],
        input_name: str | None = None,
        output_name: str | None = None,
    ):
        """Initialize TableFunction."""
        self.input_name = input_name
        self.output_name = output_name
        if isinstance(input_data, Sequence):
            self.input_data = array(input_data)
        else:
            self.input_data = input_data
        if isinstance(output_data, Sequence):
            self.output_data = array(output_data)
        else:
            self.output_data = output_data

        self.interpolate = Partial(
            interpolate_data,
            x_data=self.input_data,
            y_data=self.output_data,
        )
