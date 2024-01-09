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
"""Test functions for Delay."""
from __future__ import annotations

from jax import jacfwd
from jax import vmap

from numpy import array
from jax_sd.delay import Delay


def test_init():
    """Test initialization."""
    delay = Delay(order=1)
    assert isinstance(delay, Delay)
    assert delay.order == 1


def test_single_1st_order():
    """Test single execution of 1st order delay."""
    delay = Delay(order=1)

    delay_time = 2.0
    state0 = array([0.0])
    value = array([2.0])
    rate0 = delay.rhs(state0, value, delay_time)

    assert rate0 == array([1.0])


def test_single_3rd_order():
    """Test single execution of 3rd order delay."""
    delay = Delay(order=3)

    # Adding to delay order adds states to the system to be solved
    # States must be stacked column-wise
    delay_time = 2.0
    state0 = array([2.0, 1.0, 0.0])
    value = array([2.0])
    rate0 = delay.rhs(state0, value, delay_time)

    assert (rate0 == 3 * array([0.0, 0.5, 0.5])).all()


def test_multi_1st_order():
    """Test array executions of 1st order delay."""
    delay = Delay(order=1)

    # If we want to evaluate the RHS at several times at once, we must stack line-wise
    delay_time = 2.0
    state0 = array([[0.0], [2.0]])
    value = array([[2.0], [2.0]])
    rate0 = delay.rhs(state0, value, delay_time)

    assert (rate0 == array([[1.0], [0.0]])).all()


def test_multi_3rd_order():
    """Test array executions of 3rd order delay."""
    delay = Delay(order=3)

    # Having multiple states and evaluating at multiple times can also be done
    delay_time = 2.0
    state0 = array([[0.0, 0.0, 0.0], [2.0, 1.0, 0.0]])
    value = array([[2.0], [2.0]])
    rate0 = delay.rhs(state0, value, delay_time)

    assert (rate0 == 3 * array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]])).all()


def test_single_1st_order_jacobian():
    """Test single jacobian execution of 1st order delay."""
    delay = Delay(order=1)

    delay_time = 2.0
    state0 = array([0.0])
    value = array([2.0])

    jacobian = jacfwd(delay.rhs, argnums=range(2))
    jac_rate0 = jacobian(state0, value, delay_time)

    assert jac_rate0[0] == delay.state_space_a_matrix / delay_time
    assert jac_rate0[1] == delay.state_space_b_matrix / delay_time


def test_single_3rd_order_jacobian():
    """Test single jacobian execution of 3rd order delay."""
    delay = Delay(order=3)

    delay_time = 2.0
    state0 = array([2.0, 1.0, 0.0]).transpose()
    value = array([2.0])

    jacobian = jacfwd(delay.rhs, argnums=range(2))
    jac_rate0 = jacobian(state0, value, delay_time)

    assert (jac_rate0[0] == 3 * delay.state_space_a_matrix / delay_time).all()
    assert (jac_rate0[1] == 3 * delay.state_space_b_matrix / delay_time).all()


def test_multi_1st_order_jacobian():
    """Test array jacobian execution of 1st order delay."""
    delay = Delay(order=1)

    delay_time = 2.0
    state0 = array([[0.0], [2.0]])
    value = array([[2.0], [2.0]])

    jacobian = jacfwd(delay.rhs, argnums=range(2))
    jac_rate0 = jacobian(state0, value, delay_time)

    for i in range(2):
        assert jac_rate0[0][i][0][i] == delay.state_space_a_matrix / delay_time

    for i in range(2):
        assert jac_rate0[1][i][0][i] == delay.state_space_b_matrix / delay_time


def test_vmap_1st_order_jacobian():
    """Test array jacobian execution of 1st order delay with JAX vmap."""
    delay = Delay(order=1)

    delay_time = array([2.0, 3.0])
    state0 = array([[[0.0]], [[2.0]]])
    value = array([[[2.0]], [[2.0]]])

    jacobian = vmap(jacfwd(delay.rhs, argnums=range(2)))
    jac_rate0 = jacobian(state0, value, delay_time)

    assert all(jac_rate0[0][0] == delay.state_space_a_matrix / delay_time[0])
    assert all(jac_rate0[0][1] == delay.state_space_a_matrix / delay_time[1])

    assert all(jac_rate0[1][0] == delay.state_space_b_matrix / delay_time[0])
    assert all(jac_rate0[1][1] == delay.state_space_b_matrix / delay_time[1])
