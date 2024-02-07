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
"""World3 Capital sub-sector."""
from __future__ import annotations

from jax.numpy import arange
from jax.numpy import array
from jax.numpy import divide
from jax.numpy import multiply

from jax_sd.delay import Delay
from jax_sd.table_function import TableFunction
from jax_sd.utils import hard_clip
from jax_sd.system_dynamics_model import SystemDynamicsModel


def compute_io_gross(ic, fcaor, cuf, icor):
    """Compute function io variable."""
    io_gross = divide(multiply(1 - fcaor, multiply(ic, cuf)), icor)
    return io_gross


def compute_io(io_gross, damage):
    io = (1 - damage) * io_gross
    return io


def compute_damage(temperature, damage_lin, damage_quad):  # noqa: D103
    damage = damage_lin * temperature + damage_quad * temperature**2
    return damage


states = []
constants = {
    "damage_lin": 0.0,
    "damage_quad": 0.003467,
}
exogenous = [
    "temperature",
]
delays = {}
outputs = {
    "damage": compute_damage,
}
names_to_fullnames = {
    "damage_lin": "linear damage coefficient with temperature",
    "damage_quad": "quadratic damage coefficient with temperature",
    "temperature": "temperature increase above pre-industrial",
    "damage": "damage fraction of output",
}