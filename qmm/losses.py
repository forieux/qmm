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

"""The loss functions φ."""

import abc
from typing import Callable

from ._array import Array, namespace

__all__ = [
    "Loss",
    "Square",
    "Huber",
    "Hyperbolic",
    "HebertLeahy",
    "GemanMcClure",
    "TruncSquareApprox",
    "JaxLoss",
    "TorchLoss",
]


class Loss(abc.ABC):
    """An abstract base class for loss `φ`.

    The class has the following attributes.

    inf : float
      The value of `lim_{u→0} φ'(u) / u`.
    convex : boolean
      A flag indicating if the loss is convex (not used).
    coercive : boolean
      A flag indicating if the loss is coercive (not used).
    """

    def __init__(self, inf: float, convex: bool = False, coercive: bool = False):
        """The loss φ

        Parameters
        ----------
        inf : float
          The value of `lim_{u→0} φ'(u) / u`.
        convex : boolean
          A flag indicating if the loss is convex.
        coercive : boolean
          A flag indicating if the loss is coercive.
        """
        self.inf = inf
        self.convex = convex
        self.coercive = coercive

    @abc.abstractmethod
    def value(self, point: Array) -> Array:
        """The value `φ(·)` at given point."""
        return NotImplemented

    @abc.abstractmethod
    def gradient(self, point: Array) -> Array:
        """The gradient `φ'(·)` at given point."""
        return NotImplemented

    def gr_coeffs(self, point: Array) -> Array:
        """The Geman & Reynolds `φ'(·)/·` coefficients at given point."""
        xp = namespace(point)
        # 1 instead of 0, to divide without warning
        safe = xp.where(point == 0, 1.0, point)
        return xp.where(point == 0, self.inf, self.gradient(safe) / safe)

    def gy_coeffs(self, point: Array) -> Array:
        """The Geman & Yang `· - φ'(·)` coefficients at given point."""
        return point - self.gradient(point)

    def gr_sup(self, point: Array) -> Array:
        """The Geman & Reynolds `ψ(u)` sup.

        ψ(u) = sup_x φ(x) - u x^2 / 2
        """
        raise NotImplementedError

    def gy_sup(self, point: Array) -> Array:
        """The Geman & Yang `ξ(u)` sup.

        ξ(u) = sup_x φ(x) - (x - u)^2 / 2
        """
        raise NotImplementedError

    def __call__(self, point: Array) -> Array:
        """The value at given point."""
        return self.value(point)


class Square(Loss):
    r"""The Square loss

    .. math::

       \varphi(u) = \frac{1}{2} u^2.
    """

    def __init__(self):
        """The Square loss `φ(u) = ½ u²`."""
        super().__init__(inf=1, convex=True, coercive=True)

    def value(self, point: Array) -> Array:
        return point**2 / 2

    def gradient(self, point: Array) -> Array:
        return point

    def __repr__(self):
        return """φ(u) = ½ u²
"""


class Huber(Loss):
    r"""The convex coercive Huber loss

    .. math::

       \varphi(u) =
       \begin{cases}
          \frac{1}{2} u^2, & \text{if } u \leq \delta, \\
          \delta |u| - \frac{\delta^2}{2}, & \text{otherwise.}
       \end{cases}

    """

    def __init__(self, delta: float):
        """The Huber loss."""
        super().__init__(inf=1, convex=True, coercive=True)
        self.delta = delta

    def value(self, point: Array) -> Array:
        aux = abs(point)
        xp = namespace(point)
        return xp.where(
            aux <= self.delta, point**2 / 2, self.delta * (aux - self.delta / 2)
        )

    def gradient(self, point: Array) -> Array:
        xp = namespace(point)
        return self.delta * point / xp.maximum(abs(point), self.delta)

    def gy_sup(self, point: Array) -> Array:
        return self.delta * abs(point)

    def gr_sup(self, point: Array) -> Array:
        xp = namespace(point)
        return self.delta**2 * xp.maximum(1 / (2 * point) - 1 / 2, 0.0)

    def __repr__(self):
        return f"""{type(self)}

       ⎛
       ⎜ ½ u²,         if |u| < δ
φ(u) = ⎜
       ⎜ δ|u| - δ²/2,  otherwise.
       ⎝

with δ = {self.delta}
"""


class Hyperbolic(Loss):
    r"""The convex coercive hyperbolic loss

    .. math::

       \varphi(u) = \delta^2 \left( \sqrt{1 + \frac{u^2}{\delta^2}} -1 \right)

    This is sometimes called Pseudo-Huber.
    """

    def __init__(self, delta: float):
        """The hyperbolic loss."""
        super().__init__(inf=1, convex=True, coercive=True)
        self.delta = delta

    def value(self, point: Array) -> Array:
        xp = namespace(point)
        return self.delta**2 * (xp.sqrt(1 + (point**2) / (self.delta**2)) - 1)

    def gradient(self, point: Array) -> Array:
        xp = namespace(point)
        return point / xp.sqrt(1 + (point**2) / self.delta**2)

    def __repr__(self):
        return f"""{type(self)}
               _______
          ⎛   ╱     u²     ⎞
φ(u) = δ²⋅⎜  ╱  1 + ──  - 1⎟
          ⎝╲╱       δ²     ⎠


with δ = {self.delta}
"""


class HebertLeahy(Loss):
    r"""The non-convex coercive Hebert & Leahy loss

    .. math::

       \varphi(u) = \log \left(1 + \frac{u^2}{\delta^2} \right)

    """

    def __init__(self, delta: float):
        """The Hebert & Leahy loss."""
        super().__init__(inf=2 / delta**2, convex=False, coercive=True)
        self.delta = delta

    def value(self, point: Array) -> Array:
        xp = namespace(point)
        return xp.log(1 + point**2 / self.delta**2)

    def gradient(self, point: Array) -> Array:
        return 2 * point / (self.delta**2 + point**2)

    def __repr__(self):
        return f"""{type(self)}

          ⎛    u²⎞
φ(u) = log⎜1 + ──⎟
          ⎝    δ²⎠

with δ = {self.delta}
"""


class GemanMcClure(Loss):
    r"""The non-convex non-coervice Geman & Mc Clure loss

    .. math::

       \varphi(u) = \frac{u^2}{2\delta^2 + u^2}

    """

    def __init__(self, delta: float):
        r"""The Geman & Mc Clure loss."""
        super().__init__(1 / (delta**2), convex=False, coercive=False)
        self.delta = delta

    def value(self, point: Array) -> Array:
        return point**2 / (2 * self.delta**2 + point**2)

    def gradient(self, point: Array) -> Array:
        return 4 * point * self.delta**2 / (2 * self.delta**2 + point**2) ** 2

    def __repr__(self):
        return f"""{type(self)}

          u²
φ(u) = ─────────
       u² + 2⋅δ²

with δ = {self.delta}
"""


class TruncSquareApprox(Loss):
    r"""The non-convex non-coercive truncated square approximation

    .. math::

       \varphi(u) = 1 - \exp \left(- \frac{u^2}{2\delta^2} \right)

    """

    def __init__(self, delta: float):
        """The truncated square approximation."""
        super().__init__(inf=1 / (delta**2), convex=False, coercive=False)
        self.delta = delta

    def value(self, point: Array) -> Array:
        xp = namespace(point)
        return 1 - xp.exp(-(point**2) / (2 * self.delta**2))

    def gradient(self, point: Array) -> Array:
        xp = namespace(point)
        return point / (self.delta**2) * xp.exp(-(point**2) / (2 * self.delta**2))

    def __repr__(self):
        return f"""{type(self)}

               u²
            - ────
              2⋅δ²
φ(u) = 1 - e

with δ = {self.delta}
"""


class JaxLoss(Loss):
    """A loss `φ` given by its value, with `φ'` by automatic differentiation of JAX.

    It works with JAX arrays only, and needs JAX installed.
    """

    def __init__(
        self,
        func: Callable[[Array], Array],
        inf: float | None = None,
        convex: bool = False,
        coercive: bool = False,
    ):
        """A loss `φ` given by its value, with `φ'` computed by JAX.

        Parameters
        ----------
        func : callable
          The function `φ`, applied element-wise with `jax.numpy`.
        inf : float, optional
          The value of `lim_{u→0} φ'(u) / u`. By default `φ''(0)` computed by JAX,
          that is the limit if `φ'(0) = 0`.
        convex : boolean
          A flag indicating if the loss is convex.
        coercive : boolean
          A flag indicating if the loss is coercive.
        """
        import jax  # type: ignore[import-not-found] # pylint: disable=import-outside-toplevel

        if inf is None:
            inf = float(jax.grad(jax.grad(func))(0.0))
        super().__init__(inf=inf, convex=convex, coercive=coercive)
        self.func = func
        # `φ` is element-wise, so the gradient of `Σᵢ φ(uᵢ)` is `φ'(u)`
        self._grad = jax.jit(jax.grad(lambda point: func(point).sum()))

    def value(self, point: Array) -> Array:
        return self.func(point)

    def gradient(self, point: Array) -> Array:
        return self._grad(point)

    def __repr__(self):
        return f"{type(self)}\n\nφ = {self.func!r}\n"


class TorchLoss(Loss):
    """A loss `φ` given by its value, with `φ'` by automatic differentiation of PyTorch.

    It works with PyTorch tensors only, and needs PyTorch installed.
    """

    def __init__(
        self,
        func: Callable[[Array], Array],
        inf: float | None = None,
        convex: bool = False,
        coercive: bool = False,
    ):
        """A loss `φ` given by its value, with `φ'` computed by PyTorch.

        Parameters
        ----------
        func : callable
          The function `φ`, applied element-wise with `torch` functions.
        inf : float, optional
          The value of `lim_{u→0} φ'(u) / u`. By default `φ''(0)` computed by
          PyTorch, that is the limit if `φ'(0) = 0`.
        convex : boolean
          A flag indicating if the loss is convex.
        coercive : boolean
          A flag indicating if the loss is coercive.
        """
        import torch  # type: ignore[import-not-found] # pylint: disable=import-outside-toplevel

        if inf is None:
            inf = float(torch.func.grad(torch.func.grad(func))(torch.tensor(0.0)))
        super().__init__(inf=inf, convex=convex, coercive=coercive)
        self.func = func
        # `φ` is element-wise, so the gradient of `Σᵢ φ(uᵢ)` is `φ'(u)`
        self._grad = torch.func.grad(lambda point: func(point).sum())

    def value(self, point: Array) -> Array:
        return self.func(point)

    def gradient(self, point: Array) -> Array:
        return self._grad(point)

    def __repr__(self):
        return f"{type(self)}\n\nφ = {self.func!r}\n"
