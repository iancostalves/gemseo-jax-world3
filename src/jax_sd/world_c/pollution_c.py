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
from jax.numpy import sqrt

from jax_sd.table_function import interpolate_data
from jax_sd.world3.pollution import Pollution, constants as w3_constants, exogenous as w3_exogenous, outputs as w3_outputs, names_to_fullnames as w3_names
from jax_sd.world3.population import TableLMP
from jax_sd.system_dynamics_model import SystemDynamicsModel


def compute_ppolx(ppol, ccx, ppol70, ccx_to_ppolx):
    """Compute function ppolx variable."""
    ppolx = divide(ppol, ppol70) + ccx_to_ppolx * ccx
    return ppolx


def compute_ccx(temperature):
    ccx = sqrt(temperature)
    return ccx


# Data to simple climate pollution calibration : lifetime lost to +1°C, lifetime 1970
years_lost_to_1degC = 0.44
le_1970 = 56.112

# Calculate lifetime multiplier associated to 1°C and use Population TableFunction to
# "convert" into equivalent persistent pollution index
lmp_1degC = (le_1970 - years_lost_to_1degC) / le_1970
ppolx_data = TableLMP().input_data
lmp_data = TableLMP().output_data
ccx_to_ppolx = interpolate_data(
    x=lmp_1degC,
    x_data=lmp_data,
    y_data=ppolx_data,
    cubic=True,
)

constants = w3_constants
constants.update({"ccx_to_ppolx": ccx_to_ppolx})

exogenous = w3_exogenous
exogenous.append("temperature")

outputs = w3_outputs
outputs.update({
    "ppolx": compute_ppolx,
    "ccx": compute_ccx,
})

names = w3_names
names.update({
    "ppolx": "persistent and climate pollution index",
    "ccx": "climate change index",
    "temperature": "temperature increase above pre-industrial",
    "ccx_to_ppolx": "climate change to persistent pollution index scaling factor",
})


class ClimatePollution(SystemDynamicsModel):
    """World3 Pollution sector enhanced with climate change impacts."""

    def __init__(self):
        """Initialize Climate Pollution SystemDynamicsModel object."""
        super().__init__(
            states=Pollution().states,
            constants=list(constants.keys()),
            exogenous=exogenous,
            delays=Pollution().delays,
            outputs=outputs,
            names_to_fullnames=names,
        )
