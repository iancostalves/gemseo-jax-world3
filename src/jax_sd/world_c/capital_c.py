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

from jax_sd.world3.capital import Capital, constants as w3_constants, exogenous as w3_exogenous, outputs as w3_outputs, names_to_fullnames as w3_names
from jax_sd.system_dynamics_model import SystemDynamicsModel


# Gross and net output (before and after climate costs)
def compute_io_gross(ic, fcaor, cuf, icor):
    """Compute function io variable."""
    io_gross = divide(multiply(1 - fcaor, multiply(ic, cuf)), icor)
    return io_gross


def compute_io(io_gross, damage, abatement):
    io = (1 - damage) * (1 - abatement) * io_gross
    return io


# Damage costs -----------------------------------------------------------------
def compute_damage(temperature, damage_lin, damage_quad):  # noqa: D103
    damage = damage_lin * temperature + damage_quad * temperature**2
    return damage


# Abatement costs --------------------------------------------------------------
def compute_backstop_price(  # noqa: D103
    time,
    backstop_price_decline_rate,
    backstop_price_2050,
):
    backstop_price = backstop_price_2050 * (1 + backstop_price_decline_rate) ** (
        2050 - time
    )
    return backstop_price


# Output share to mitigate to net-zero
def compute_backstop_share(backstop_price, emission_intensity, abate_exp):
    backstop_share = 1e-3 * backstop_price * emission_intensity / abate_exp
    return backstop_share


# Abatement cost (ratio of output lost)
def compute_abatement(emission_control, backstop_share, abate_exp):  # noqa: D103
    abatement = backstop_share * emission_control**abate_exp
    return abatement


constants = w3_constants
constants.update({
    "damage_lin": 0.0,
    "damage_quad": 0.003467,
    "backstop_price_2050": 515.0,
    "backstop_price_decline_rate": 0.01,
    "abate_exp": 2.6,
})

exogenous = w3_exogenous
exogenous.extend(["temperature", "emission_control"])

outputs = w3_outputs
outputs.update({
    "io": compute_io,
    "io_gross": compute_io_gross,
    "damage": compute_damage,
    "backstop_price": compute_backstop_price,
    "backstop_share": compute_backstop_share,
    "abatement": compute_abatement,
})

names = w3_names
names.update({
    "io_gross": "gross industrial output (before climate costs)",
    "io": "net industrial output (after climate costs)",
    "damage_lin": "linear damage coefficient with temperature",
    "damage_quad": "quadratic damage coefficient with temperature",
    "temperature": "temperature increase above pre-industrial",
    "damage": "damage fraction of output",
    "backstop_price_2050": "price to abate all emissions in 2050",
    "backstop_price_decline_rate": "decline rate of backstop price",
    "abate_exp": "exponent of abatement cost function",
    "emission_control": "emissions control rate",
    "backstop_price": "price to abate all emissions",
    "backstop_share": "share of output to abate all emissions",
    "abatement": "abatement fraction of output",
})


class ClimateCapital(SystemDynamicsModel):
    """World3 Capital sector extended with climate damage and abatement cost calculations."""

    def __init__(self):
        """Initialize Climate Capital SystemDynamicsModel object."""
        super().__init__(
            states=Capital().states,
            constants=list(constants.keys()),
            exogenous=exogenous,
            delays=Capital().delays,
            outputs=outputs,
            names_to_fullnames=names,
        )
