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
"""Test functions for TableFunction."""
from __future__ import annotations

from numpy import array

from jax.numpy import diag
from jax import grad
from jax import jacfwd
from jax import vmap

from jax_sd.table_function import TableFunction


class DummyTable(TableFunction):
    """Dummy TableFunction object float data points."""

    def __init__(self):
        """Init."""
        super().__init__(array([0.0, 1.0, 2.0]), array([2.0, 4.0, 10.0]), "linear")


def test_init():
    """Test initialization."""
    table = DummyTable()
    assert isinstance(table, TableFunction)


def test_float_interp():
    """Test interpolation with float input."""
    t = DummyTable()
    x = 0.5
    y = t.interpolate(x)
    assert y == 3.0


def test_array_interp():
    """Test interpolation with array input."""
    t = DummyTable()
    x = array([0.0, 0.5, 1.0, 1.5, 2.0])
    y = t.interpolate(x)
    assert (y == array([2.0, 3.0, 4.0, 7.0, 10.0])).all()


def test_jax_derivative():
    """Test interpolation derivative for float input."""
    t = DummyTable()
    # grad transformation works only for scalar inputs and scalar outputs
    derivative = grad(t.interpolate)

    assert derivative(0.5) == 2
    assert derivative(1.5) == 6


def test_jax_jacobian():
    """Test interpolation jacobian for array input."""
    t = DummyTable()
    jacobian = jacfwd(t.interpolate)

    # For vectorized inputs, outputs are also vectorized, hence the jacobian is a
    # matrix out_i = f(in_1, in_2, ..., in_i, ...)
    # This is not practical because we know each out_i depends only on in_i,
    # resulting in a sparse jacobian (diagonal)
    assert (
        jacobian(array([0.1, 0.9, 1.1, 1.9])) == diag(array([2.0, 2.0, 6.0, 6.0]))
    ).all()
    assert (
        jacobian(array([0.1, 0.9, 1.1, 1.9])) == diag(array([2.0, 2.0, 6.0, 6.0]))
    ).all()


def test_jax_vmap_derivative():
    """Test interpolation vectorized gradient instead of jacobian."""
    t = DummyTable()
    # One way to avoid using sparse jacobians we can also vectorize the grad
    # operator ensuring the program view each out_i as a function of in_i alone
    derivative = vmap(grad(t.interpolate))

    # Instead of a matrix, the result is a vector [Dout_1/Din_1 , Dout_2/Din_2, ...]
    assert (
        derivative(array([0.1, 0.9, 1.1, 1.9])) == array([2.0, 2.0, 6.0, 6.0])
    ).all()
    assert (
        derivative(array([0.1, 0.9, 1.1, 1.9])) == array([2.0, 2.0, 6.0, 6.0])
    ).all()
