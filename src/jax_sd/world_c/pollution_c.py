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
"""World3 Pollution sub-sector."""
from __future__ import annotations

from jax.numpy import divide

from jax_sd.world3.pollution import Pollution, constants as w3_constants, exogenous as w3_exogenous, outputs as w3_outputs, names_to_fullnames as w3_names
from jax_sd.system_dynamics_model import SystemDynamicsModel


def compute_ppolx(ppol, ppol70, tempx):
    """Compute function ppolx variable."""
    ppolx = divide(ppol, ppol70) + tempx
    return ppolx


def compute_tempx(temperature, temp_to_ppolx):
    tempx = temperature * temp_to_ppolx
    return tempx

# 1°C d'anomalie -> -0.44 anneés / le 2020
# LE 2020 - .44 années / LE 2020 -> ratio de LE perdu
# inverser table LMP -> ppolx correspondant à 1° -> temp_to_ppolx


constants = {**w3_constants, **{"temp_to_ppolx": 0.5}}
exogenous = w3_exogenous.append("temperature")
outputs = w3_outputs.update({
    "ppolx": compute_ppolx,
    "tempx": compute_tempx,
})
names = w3_names.update({
    "ppolx": "persistent and climate pollution index",
    "tempx": "climate pollution index",
    "temperature": "temperature increase above pre-industrial",
    "temp_to_ppolx": "temperature to index scaling factor",
})


class ClimatePollution(SystemDynamicsModel):

    def __init__(self):
        """Initialize Pollution SystemDynamicsModel object."""
        super().__init__(
            states=Pollution.states,
            constants=list(constants.keys()),
            exogenous=exogenous,
            delays=Pollution.delays,
            outputs=outputs,
            names_to_fullnames=names,
        )