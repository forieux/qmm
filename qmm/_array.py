# Q-MM: A Python Quadratic Majorization Minimization toolbox
# Copyright (C) 2021-2026 François Orieux <francois.orieux@universite-paris-saclay.fr>

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Helpers for arrays of any library that follows the array API standard.

The arrays given by the user select the library, with `array-api-compat`.
"""

from typing import Any

import array_api_compat.numpy
from array_api_compat import array_namespace

type Array = Any


def namespace(*args) -> Any:
    """Return the array API namespace of `args`, NumPy if they are all scalars."""
    arrays = [arg for arg in args if not isinstance(arg, (int, float, complex))]
    return array_namespace(*arrays) if arrays else array_api_compat.numpy


def vect(arr: Array) -> Array:
    """Return `arr` as a column vector. A scalar, like `b = 0` without data, is
    returned as is."""
    if isinstance(arr, (int, float)):
        return arr
    return namespace(arr).reshape(arr, (-1, 1))


def rdot(left: Array, right: Array) -> Array:
    """Return the real part of the dot product `xᴴy`, for any shapes of same size."""
    xp = namespace(left)
    return xp.real(xp.sum(xp.conj(vect(left)) * vect(right)))


def rmatmul(left: Array, right: Array) -> Array:
    """Return the real part of the matrix product `AᴴB`."""
    xp = namespace(left)
    return xp.real(matmul(xp.conj(left).T, right))


def matmul(left: Array, right: Array) -> Array:
    """Return `AB`, with the type promotion that PyTorch doesn't do for `@`."""
    xp = namespace(left, right)
    dtype = xp.result_type(left, right)
    return xp.matmul(
        xp.astype(left, dtype, copy=False), xp.astype(right, dtype, copy=False)
    )
