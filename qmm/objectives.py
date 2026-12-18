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

"""The objective functions `μ Ψ(Vx - ω)` and their sum."""

import abc
import collections.abc
import itertools
import math
from typing import Callable, MutableSequence, Sequence, cast

from ._array import Array, namespace, rdot, rmatmul, vect
from .losses import Loss

__all__ = [
    "BaseObjective",
    "MixedObjective",
    "Objective",
    "QuadObjective",
    "Vmin",
    "Vmax",
]

type ArrOrSeq = Array | Sequence[Array]


def check_not_list(out: ArrOrSeq) -> Array:
    """Return `out`, an operator output, or raise if it is a list of array"""
    if isinstance(out, list):
        raise TypeError(
            "An operator that returns a list requires `data` as a list of array. "
            "Otherwise, use one objective for each output."
        )
    return cast(Array, out)


class Stacked:
    """A wrapper for list of array feature.

    Interface for operator callable like

         |V1|   y1
    Vx = |: | = :
         |Vq|   yq

    associated with a list of output y = [y1, ..., yq].

    If output shapes of V_i are shape_i, the `Stacked` operator return a
    vectorized array of shape (M, 1) = (sum(prod(shape_i) for all i), 1).

    Two methods are implemented.

    - `operator` takes an array `x` in shape (N, ..., P), apply the callable
      `V`, and return a the concatenation of [y1, ..., yq] in a array `y` of
      shape (M, 1).

    - `adjoint` takes an array `y` in shape (M, 1), split in a list `[y1, ...
      yq]` and apply the callable `Vᵀ`.

    Attributes
    ----------
    - shapes : list of tuple
      The list of output shape
    - data: array
      The vectorized data.

    """

    def __init__(
        self,
        operator: Callable[[Array], Sequence[Array]],
        adjoint: Callable[[Sequence[Array]], Array],
        shapes: list[tuple[int]],
    ):
        """A wrapper for list of array feature.

        Parameters
        ----------
        - operator: callable
          Apply V
        - adjoint: callable
          Apply Vᵀ
        - shapes: list of shape
          Shape of each output of Vx.
        """
        self.shapes = shapes
        self._operator = operator
        self._adjoint = adjoint
        self._idx = [0, *itertools.accumulate(math.prod(shape) for shape in shapes)]

    @staticmethod
    def list2vec(arr_list: Sequence[Array]) -> Array:
        """Vectorize a list of array."""
        xp = namespace(*arr_list)
        return xp.concat([vect(arr) for arr in arr_list], axis=0)

    def vec2list(self, arr: Array) -> list[Array]:
        """De-vectorize to a list of array."""
        xp = namespace(arr)
        return [
            xp.reshape(arr[self._idx[i] : self._idx[i + 1]], shape)
            for i, shape in enumerate(self.shapes)
        ]

    def operator(self, point: Array) -> Array:
        """Return `Vx` as array."""
        return self.list2vec(self._operator(point))

    def adjoint(self, point: Array) -> Array:
        """Return `Vᵀx` from array."""
        return self._adjoint(self.vec2list(point))


class BaseObjective(abc.ABC):
    r"""An abstract base class for objective function

    .. math::
        J(x) = \mu \Psi \left(V x - \omega \right)

    with :math:`\Psi(u) = \sum_i \varphi(u_i)`.

    Attributes
    ----------
    calc_objv: boolean
        If true, compute the objective value when gradient is computed and store
        in `lastgv` attribute (False by default).
    name: str
        The name of the objective.
    lastv: float
        The last evaluated value of the objective (0 by default).
    lastgv: float
        The value of objective obtained during gradient computation (0 by default).
    """

    def __init__(self, hyper=1, name=""):
        self.lastgv = 0
        self.lastv = 0
        self.calc_objv = False
        self._hyper = hyper
        self.name = name

    @property
    def hyper(self) -> float:
        """The read-only hyperparameter value `μ`."""
        return self._hyper

    @abc.abstractmethod
    def operator(self, point: Array) -> Array:
        """Compute the output of `Vx`."""
        return NotImplemented

    @abc.abstractmethod
    def value(self, point: Array) -> float:
        """Compute the value at current point."""
        return NotImplemented

    @abc.abstractmethod
    def gradient(self, point: Array) -> Array:
        """Compute the gradient at current point."""
        return NotImplemented

    def val_grad(self, point: Array) -> tuple[float, Array]:
        """Compute and return the value and gradient at current point."""
        grad = self.gradient(point)
        val = self.value(point)
        return val, grad

    @abc.abstractmethod
    def norm_mat_major(self, vecs: Array, point: Array) -> Array:
        """Return the normal matrix of the quadratic major function.

        Given vectors `W = V·S`, return `μ Wᵀ·diag(b)·W`

        where S are the vectors defining a subspace and `b` are Geman &
        Reynolds coefficients at given `point`.

        Parameters
        ----------
        vecs : array
            The `W` vectors.
        point : array
            The given point where to compute Geman & Reynolds coefficients `b`.

        Returns
        -------
        out : array
            The normal matrix
        """
        return NotImplemented

    def grad_major(self, point: Array) -> tuple[Array, Callable[[Array], Array]]:
        """Return the gradient and the normal matrix function of the major.

        `mmmg` and `mmcg` call this method once per iteration. The default calls
        `gradient` and `norm_mat_major`. Subclassing is recommended for possible
        optimisation.

        Parameters
        ----------
        point : array
            The point where to compute the gradient and the major.

        Returns
        -------
        grad : array
            The gradient at `point`.
        major : callable
            The function `vecs ↦ norm_mat_major(vecs, point)`.
        """
        return self.gradient(point), lambda vecs: self.norm_mat_major(vecs, point)

    def grad_major_vx(
        self,
        point: Array,
        Vx: Array,  # pylint: disable=invalid-name
    ) -> tuple[Array, Callable[[Array], Array]]:
        """Like `grad_major`, with `Vx` given by the solver: `V` isn't applied."""
        return self.grad_major(point)

    def __call__(self, point: Array) -> float:
        return self.value(point)

    def __add__(self, objv: "BaseObjective | MixedObjective"):
        return MixedObjective([self]).__add__(objv)

    def __radd__(self, objv: int):
        return MixedObjective([self]).__radd__(objv)


class MixedObjective(collections.abc.MutableSequence):
    r"""Represents a mixed objective function

    .. math::
        J(x) = \sum_k \mu_k \Psi_k \left(V_k x - \omega_k \right)

    This is a `Sequence` (or list-like) and instance of this class can be used
    in optimization algorithms.

    """

    def __init__(self, objv_list: MutableSequence[BaseObjective]):
        r"""A mixed objective function

        `J(x) = ∑ₖ μₖ ψₖ(Vₖ·x - ωₖ)`.

        Parameters
        ----------
        objv_list: list of `BaseObjective`

        """
        self._objv_list = objv_list

    @property
    def lastv(self):
        """Return the value of objectives obtained during gradient computation."""
        return sum(o.lastv for o in self._objv_list)

    def __getitem__(self, key):
        return self._objv_list.__getitem__(key)

    def __setitem__(self, key, value):
        return self._objv_list.__setitem__(key, value)

    def __delitem__(self, key):
        return self._objv_list.__delitem__(key)

    def __len__(self):
        return len(self._objv_list)

    def insert(self, index, value):
        return self._objv_list.insert(index, value)

    def value(self, point: Array) -> float:
        """The value J(x)"""
        return sum(o.value(point) for o in self._objv_list)

    def gradient(self, point: Array) -> Array:
        """The gradient ∇J(x)"""
        return cast(Array, sum(o.gradient(point) for o in self._objv_list))

    def val_grad(self, point: Array) -> tuple[float, Array]:
        """Compute and return the value and gradient at current point."""
        vals_grads = [o.val_grad(point) for o in self._objv_list]
        val = sum(val for val, _ in vals_grads)
        grad = cast(Array, sum(grad for _, grad in vals_grads))
        return val, grad

    def __call__(self, point: Array) -> float:
        return self.value(point)

    def __add__(self, objv: "BaseObjective | MixedObjective"):
        """Return a new flat `MixedObjective`, operands are not modified."""
        if isinstance(objv, BaseObjective):
            return MixedObjective([*self._objv_list, objv])
        if isinstance(objv, MixedObjective):
            return MixedObjective([*self._objv_list, *objv._objv_list])
        return NotImplemented

    def __radd__(self, objv: int):
        """Support `sum()`, that starts with `0 + objective`."""
        if isinstance(objv, int) and objv == 0:
            return MixedObjective(list(self._objv_list))
        return NotImplemented

    # Unlike a list, `+=` takes an objective, not any iterable
    def __iadd__(  # type: ignore[override]
        self, objv: "BaseObjective | MixedObjective"
    ):
        """Add in place to this `MixedObjective`."""
        if isinstance(objv, BaseObjective):
            self._objv_list.append(objv)
        elif isinstance(objv, MixedObjective):
            self._objv_list.extend(list(objv._objv_list))
        else:
            return NotImplemented
        return self


class Objective(BaseObjective):
    r"""An objective function defined as

    .. math::
        J(x) = \mu \Psi \left(V x - \omega \right)

    with :math:`\Psi(u) = \sum_i \varphi(u_i)`.

    The instance attributes are:

    data : array
        The `data` array, or the vectorized list of array given at init.
    hyper : float
        The hyperparameter value `μ`.
    loss : Loss
        The loss `φ`.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        operator: Callable[[Array], ArrOrSeq],
        adjoint: Callable[[ArrOrSeq], Array],
        loss: "Loss",
        data: ArrOrSeq | None = None,
        hyper: float = 1,
        name: str = "",
    ):
        """An objective function `μ ψ(Vx - ω)`.

        Parameters
        ----------
        operator: callable
            A callable that compute the output `Vx`.
        adjoint: callable
            A callable that compute `Vᵀe`.
        loss: Loss
            The loss `φ`.
        data: array or list of array, optional
            The data vector `ω`.
        hyper: float, optional
            The hyperparameter `μ`.
        name: str, optional
            The name of the objective.

        Notes
        -----
        If `data` is a list of array, `operator` must return a similar list with
        arrays of same shape, and `adjoint` must accept a similar list also.

        In that case, however, and for algorithm purpose, everything is
        internally stacked as a column vector and values are therefore copied,
        by using a `Stacked` object. This is not efficient but flexible. Users
        are encouraged to do the vectorization themselves instead of using this
        "list of array" feature.

        If `operator` returns a list, `data` must be a list. Without data, use
        one objective for each output.

        The residual `Vx - ω` must be real: losses `φ` are not defined for
        complex values. Use `QuadObjective` for complex quadratic terms.

        """
        super().__init__(hyper=hyper, name=name)
        # `_op` is `V`, since the `operator` method adds a check of its output.
        # `_adj` is `Vᵀ`, private like `_op`: there is no `adjoint` method.
        if isinstance(data, list):
            # With `data` as a list, `operator` returns a list
            stacked = Stacked(
                cast(Callable[[Array], Sequence[Array]], operator),
                adjoint,
                [dat.shape for dat in data],
            )
            self._op: Callable[[Array], ArrOrSeq] = stacked.operator
            self._adj: Callable[[Array], Array] = stacked.adjoint
            self.data: ArrOrSeq | float = stacked.list2vec(data)
        else:
            self._op = operator
            self._adj = adjoint
            self.data = 0 if data is None else data

        self.loss = loss

    def operator(self, point: Array) -> Array:
        return check_not_list(self._op(point))

    def value(self, point: Array) -> float:
        """The value of the objective function at given point

        Return `μ ψ(Vx - ω)`.
        """
        self.lastv = self._weighted_loss(self.operator(point) - self.data)
        return self.lastv

    def gradient(self, point: Array) -> Array:
        """The gradient at given point

        Return `μ Vᵀφ'(Vx - ω)`.
        """
        return self._backproject_loss(self.operator(point) - self.data)

    def _weighted_loss(self, residual: Array) -> float:
        xp = namespace(residual)
        return self.hyper * xp.sum(self.loss(residual))

    def _backproject_loss(self, residual: Array) -> Array:
        if self.calc_objv:
            self.lastgv = self._weighted_loss(residual)
        return self.hyper * self._adj(self.loss.gradient(residual))

    def val_grad(self, point: Array) -> tuple[float, Array]:
        """Compute and return the value and gradient at current point.

        `V` is applied once."""
        residual = self.operator(point) - self.data
        self.lastv = self._weighted_loss(residual)
        if self.calc_objv:
            self.lastgv = self.lastv
        return self.lastv, self.hyper * self._adj(self.loss.gradient(residual))

    def grad_major(self, point: Array) -> tuple[Array, Callable[[Array], Array]]:
        """Return the gradient and the normal matrix function of the major.

        `V` is applied once. See `BaseObjective.grad_major`."""
        return self.grad_major_vx(point, self.operator(point))

    def grad_major_vx(
        self,
        point: Array,
        Vx: Array,  # pylint: disable=invalid-name
    ) -> tuple[Array, Callable[[Array], Array]]:
        """Like `grad_major` without applying `V`. See `BaseObjective.grad_major_vx`."""
        residual = Vx - self.data
        coeffs = vect(self.loss.gr_coeffs(residual))
        return (
            self._backproject_loss(residual),
            lambda vecs: self.hyper * rmatmul(vecs, coeffs * vecs),
        )

    def norm_mat_major(self, vecs: Array, point: Array) -> Array:
        return self.hyper * rmatmul(vecs, vect(self.gr_coeffs(point)) * vecs)

    def gr_coeffs(self, point: Array) -> Array:
        """The Geman & Reynolds coefficients at given point

        Given `x` return `φ'(Vx - ω) / (Vx - ω)`.
        """
        obj = self.operator(point) - self.data
        return self.loss.gr_coeffs(obj)

    def gy_coeffs(self, point: Array) -> Array:
        """The Geman & Yang coefficients at given point

        Given `x` return `Vx - φ'(Vx - ω)`.
        """
        aux = self.operator(point)
        return aux - self.loss.gradient(aux - self.data)

    def __repr__(self):
        return f"{self.name} ({type(self).__name__}, loss: {type(self.loss).__name__}), hyper {self.hyper}, last eval {self.lastv}"


class QuadObjective(BaseObjective):
    r"""A quadratic objective function

    .. math::
        :nowrap:

        \begin{equation}
        \begin{aligned}
        J(x) & = \frac{1}{2} \mu \|V x - \omega\|_B^2 \\
             & = \frac{1}{2} \mu (V x - \omega)^tB(V x - \omega)
        \end{aligned}
        \end{equation}

    The instance attributes are:

    hyper : float
        The hyperparameter value `μ`.
    VtB_data : array
        The retroprojected data `μ VᵀBω`.
    constant : float
        The constant value `μ ωᵀBω`.
    """

    def __init__(  # pylint: disable=too-many-arguments
        self,
        operator: Callable[[Array], ArrOrSeq],
        adjoint: Callable[[ArrOrSeq], Array],
        hessp: Callable[[Array], Array] | None = None,
        data: Array | None = None,
        hyper: float = 1,
        invcovp: Callable[[Array], Array] | None = None,
        name: str = "",
    ):
        """A quadratic objective `½ μ ||Vx - ω||²_B`

        Parameters
        ----------
        operator: callable
            A callable that compute the output `Vx`.
        adjoint: callable
            A callable that compute `Vᵀe`.
        hessp: callable, optional
            A callable that compute `Qx` as `Qx = VᵀBVx`. Must take a parameter
            like `operator` and return a parameter like `adjoint` (`x`-like in
            both case).
        data: array or list of array, optional
            The data vector `ω`.
        hyper: float, optional
            The hyperparameter `μ`.
        invcovp: callable, optional
            A callable, that take a parameter like `adjoint` and return like
            `operator` (`ω`-like in both case), that apply the inverse
            covariance, or metric, `B=Σ⁻¹`. Equivalent to Identity if `None`.
        name: str, optional
            The name of the objective.

        Notes
        -----
        The `hessp` (`Q`) callable is used for gradient computation as `∇ = μ
        (Qx - b)` where `b = VᵀBω` instead of `∇ = μ VᵀB(Vx - ω)`. This is
        optional and in some case can be more efficient. Use it only in that case.

        The variable `b = VᵀBω` is computed once, at first use.

        """
        super().__init__(hyper=hyper, name=name)

        self._unvec_op = operator
        # `_op` is `V`, since the `operator` method adds a check of its output.
        # `_adj` is `Vᵀ`. It is private since with `data` as a list, it takes the
        # list, not the output of `operator` like in `Objective`.
        if isinstance(data, list):
            self._stacked: Stacked | None = Stacked(
                operator, adjoint, [dat.shape for dat in data]
            )
            self._op: Callable = self._stacked.operator
        else:
            self._stacked = None
            self._op = operator
        # Shape of `Vx`, needed to apply `B` in `norm_mat_major`
        self._out_shape = getattr(data, "shape", None)
        self._adj = adjoint
        self._data = data

        self._metric = invcovp is not None
        if invcovp is None:
            self.invcovp = lambda x: x  # Identity
        elif invcovp is not None:
            self.invcovp = invcovp

        # With `hessp`, `Q` may be cheaper than `V` then `Vᵀ`: `Vx` is not used
        self._user_hessp = hessp is not None
        if hessp is not None:
            self.hessp = lambda x: hyper * hessp(x)
        else:
            self.hessp = lambda x: hyper * adjoint(self.invcovp(operator(x)))

        if data is None:
            # b = μ VᵀBω
            self._vtb_data: Array | float | None = 0
            # c = μ ωᵀBω
            self._cst: float | None = 0
        else:
            # Lazy computation of second term b and constant c
            self._vtb_data = None
            self._cst = None

    @property
    def VtB_data(self):  # pylint: disable=invalid-name
        """The second term b = μ ∑ᵢ VᵢᵀBᵢωᵢ"""
        if self._vtb_data is None:
            self._vtb_data = self.hyper * self._adj(self.invcovp(self._data))
        return self._vtb_data

    @property
    def constant(self):
        """The constant c = μ ∑_i ωᵢᵀBᵢωᵢ"""
        if self._cst is None:
            if isinstance(self._data, list):
                self._cst = self.hyper * sum(
                    rdot(y, By) for y, By in zip(self._data, self.invcovp(self._data))
                )
            else:
                self._cst = self.hyper * rdot(self._data, self.invcovp(self._data))
        return self._cst

    def operator(self, point: Array) -> Array:
        return check_not_list(self._op(point))

    def value(self, point: Array) -> float:
        """The value of the objective function at given point

        Return `½ μ ||Vx - ω||²_B`.
        """
        # Compute J(x) = ½ (μ xVᵀBVx - 2 xᵀb + c), with b = μVᵀBω and c = μωᵀBω
        Vx = self._unvec_op(point)  # pylint: disable=invalid-name
        # xVᵀBVx
        if isinstance(Vx, list):
            self.lastv = self.hyper * sum(
                rdot(Vx_i, BVx_i) for Vx_i, BVx_i in zip(Vx, self.invcovp(Vx))
            )
        else:
            self.lastv = self.hyper * rdot(Vx, self.invcovp(Vx))
        self.lastv = (self.lastv - 2 * rdot(point, self.VtB_data) + self.constant) / 2
        return self.lastv

    def gradient(self, point: Array) -> Array:
        """The gradient at given point

        Return `∇ = μ (Qx - b) = μ VᵀB(Vx - ω)`.

        Notes
        -----
        Objective value is always computed with low overhead thanks to the
        relation

        `J(x) = ½ (xᵀ∇ - xᵀb + μ ωᵀBω)`.
        """
        hessp = self.hessp(point)
        self.lastgv = self.value_hessp(point, hessp)
        return hessp - self.VtB_data

    def grad_major_vx(
        self,
        point: Array,
        Vx: Array,  # pylint: disable=invalid-name
    ) -> tuple[Array, Callable[[Array], Array]]:
        """Like `grad_major` without applying `V`, if `hessp` is not given. See
        `BaseObjective.grad_major_vx`."""
        if self._user_hessp:
            return self.grad_major(point)
        if self._stacked is not None:  # `invcovp` and `adjoint` take the list
            Vx = self._stacked.vec2list(Vx)
        hessp = self.hyper * self._adj(self.invcovp(Vx))
        self.lastgv = self.value_hessp(point, hessp)
        return hessp - self.VtB_data, lambda vecs: self.norm_mat_major(vecs, point)

    def val_grad(self, point: Array) -> tuple[float, Array]:
        """Compute and return the value and gradient at current point.

        The value comes from the gradient computation, without applying `V`
        again."""
        grad = self.gradient(point)
        self.lastv = self.lastgv
        return self.lastv, grad

    def value_hessp(self, point, hessp):
        """Return `J(x)` value at low cost given `x` and `q = Qx`

        thanks to the relation

        `J(x) =  ½ (xᵀq - 2 xᵀb + μ ωᵀBω)`."""
        return (rdot(point, hessp) - 2 * rdot(point, self.VtB_data) + self.constant) / 2

    def value_residual(self, point, residual):
        """Return `J(x)` value at low cost given `x` and `r = b - Qx`

        thanks to the relation

        `J(x) =  ½ (xᵀ(-b - r) + μ ωᵀBω)`."""
        return (rdot(point, -self.VtB_data - residual) + self.constant) / 2

    def norm_mat_major(self, vecs: Array, point: Array) -> Array:
        """Return `μ WᵀBW`"""
        if not self._metric:
            return self.hyper * rmatmul(vecs, vecs)
        # Apply `B` to each column of `vecs`, a matrix of vectorized `Vx`
        xp = namespace(vecs)
        if self._stacked is not None:
            bcols = [
                self._stacked.list2vec(self.invcovp(self._stacked.vec2list(col)))
                for col in vecs.T
            ]
        else:
            if self._out_shape is None:
                self._out_shape = self.operator(point).shape
            bcols = [
                vect(self.invcovp(xp.reshape(col, self._out_shape))) for col in vecs.T
            ]
        return self.hyper * rmatmul(vecs, xp.concat(bcols, axis=1))


class Vmin(BaseObjective):
    r"""A minimum value objective function

    .. math::

        J(x) = \frac{1}{2} \mu \|\min(x - m, 0)\|_2^2.

    vmin : float
        The minimum value `m`.
    hyper : float
        The hyperparameter value `μ`.
    """

    def __init__(self, vmin: float, hyper: float, name: str = ""):
        """A minimum value objective function

        `J(x) = ½ μ ||min(x - m, 0)||²`.

        Parameters
        ----------
        vmin : float
            The minimum value `m`.
        hyper : float
            The hyperparameter value `μ`.
        name: str
            The name of the objective.
        """
        super().__init__(hyper=hyper, name=name)
        self.vmin = vmin

    def operator(self, point: Array) -> Array:
        """Return `x`: the quadratic majorant `½ μ ||x - x₀||²` is in `x`."""
        return point

    def value(self, point: Array) -> float:
        """Return the value at current point."""
        excess = self._excess(point)
        return self.hyper * rdot(excess, excess) / 2

    def gradient(self, point: Array) -> Array:
        excess = self._excess(point)
        if self.calc_objv:
            self.lastgv = self.hyper * rdot(excess, excess) / 2
        return self.hyper * excess

    def _excess(self, point: Array) -> Array:
        xp = namespace(point)
        return xp.clip(point - self.vmin, max=0)

    def norm_mat_major(self, vecs: Array, point: Array) -> Array:
        return self.hyper * rmatmul(vecs, vecs)


class Vmax(BaseObjective):
    r"""A maximum value objective function

    .. math::

        J(x) = \frac{1}{2} \mu \|\max(x - M, 0)\|_2^2.

    vmax : float
        The maximum value `M`.
    hyper : float
        The hyperparameter value `μ`.
    """

    def __init__(self, vmax: float, hyper: float, name: str = ""):
        """A maximum value objective function

        Return `J(x) = ½ μ ||max(x - M, 0)||²`.

        Parameters
        ----------
        vmax : float
            The maximum value `M`.
        hyper : float
            The hyperparameter value `μ`.
        name: str
            The name of the objective.
        """
        super().__init__(hyper=hyper, name=name)
        self.vmax = vmax

    def operator(self, point: Array) -> Array:
        """Return `x`: the quadratic majorant `½ μ ||x - x₀||²` is in `x`."""
        return point

    def value(self, point: Array) -> float:
        """Return the value at current point."""
        excess = self._excess(point)
        return self.hyper * rdot(excess, excess) / 2

    def gradient(self, point: Array) -> Array:
        excess = self._excess(point)
        if self.calc_objv:
            self.lastgv = self.hyper * rdot(excess, excess) / 2
        return self.hyper * excess

    def _excess(self, point: Array) -> Array:
        return namespace(point).clip(point - self.vmax, min=0)

    def norm_mat_major(self, vecs: Array, point: Array) -> Array:
        return self.hyper * rmatmul(vecs, vecs)
