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
#        :author:   Clement Mabileau
#    OTHER AUTHORS   - MACROSCOPIC CHANGES
"""Utilities for computing the Human Welfare Index (HWI) from its components.

This module provides helper functions for calculating the HWI as the arithmetic
mean of life expectancy index (LEI), education index (EI), and GDP index (GDPI).
"""


def compute_hwi(lei, ei, gdpi):
    """Compute the Human Welfare Index (HWI) as the arithmetic mean of three component indices.

    The HWI is a composite indicator intended to summarize overall human welfare by
    aggregating:

    - lei: Life Expectancy Index component (normalized measure of life expectancy)
    - ei: Education Index component (normalized measure of educational attainment)
    - gdpi: GDP Index component (normalized measure of income or GDP per capita)

    All three inputs are expected to be numeric values on a comparable, normalized scale
    (typically between 0 and 1). The function returns their simple average.

    Parameters
    ----------
    lei : float
        Life Expectancy Index component.
    ei : float
        Education Index component.
    gdpi : float
        GDP Index component.

    Returns
    -------
    float
        The computed Human Welfare Index.
    """
    hwi = (lei + ei + gdpi) / 3
    return hwi
