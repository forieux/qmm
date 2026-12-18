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

"""The optimization algorithms and their result."""

import time
from contextlib import contextmanager
from functools import wraps
from typing import Callable, Sequence, cast

from ._array import Array, matmul, namespace, rdot, rmatmul, vect
from .objectives import BaseObjective, QuadObjective

__all__ = [
    "OptimizeResult",
    "mmmg",
    "mmcg",
    "lcg",
    "pcg",
    "vectorize",
]

# `Vx` is updated by linearity in `mmmg` and `mmcg`, and computed exactly at
# this period to bound the rounding errors.
REFRESH = 50


class OptimizeResult(dict):  # pylint: disable=too-many-instance-attributes
    """Represents the optimization result.

    x: array
        The solution of the optimization, with same shape than `x0`.
    success: bool
        Whether or not the optimizer exited successfully.
    status: int
        Termination status of the optimizer. Its value depends on the underlying
        solver. Refer to message for details.
    message: str
        Description of the cause of the termination.
    nit: int
        Number of updates of `x` performed by the optimizer.
    njev: int
        The same value as `nit`.
    diff: list of float
        The value of ||x_{k+1} - x_{k}||² at each update, `nit` values.
    time: list of float
        The time at each `x`, from `x0` included, starting at 0, in seconds.
    fun: float
        The value of the objective function at `x`. `None` if not computed.
    objv_val: list of float
        The objective value at each `x`, from `x0` included. Empty if not
        computed, see `calc_objv` of the optimization algorithm.
    jac: array
        The gradient of the objective function at `x`.
    grad_norm: list of float
        The gradient norm at each `x`, from `x0` included.

    Notes
    -----
    A callback receives the result after each update of `x`, with up-to-date
    attributes. `x` has the shape of `x0`. Each update gives a new array, that
    can be kept without copy.

    The arrays `x` and `jac` come from the library of `x0`, on the same device.
    The other values are Python numbers.

    :class:`OptimizeResult` mimes `OptimizeResult` of scipy for compatibility.

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.jac = None
        self.success = False
        self.status = 99
        self.message = "NA"
        self.njev = 0
        self.nit = 0
        self.grad_norm = []
        self.diff = []
        self.time = []
        self.objv_val = []
        self.x = None  # pylint: disable=invalid-name

    @property
    def fun(self):
        """Last objective value"""
        if len(self.objv_val) != 0:
            return self.objv_val[-1]
        return None

    @fun.setter
    def fun(self, value):
        self.objv_val.append(value)

    def __getattr__(self, name):
        if name == "fun":
            return self["objv_val"][-1]
        if name in self:
            return self[name]
        raise AttributeError("No such attribute: " + name)

    def __setattr__(self, name, value):
        if name == "fun":
            self["objv_val"].append(value)
        self[name] = value

    def __delattr__(self, name):
        if name in self:
            del self[name]
        else:
            raise AttributeError("No such attribute: " + name)

    def __repr__(self):
        if self.keys():
            rjust = max(map(len, list(self.keys()))) + 1
            return "\n".join(
                [k.rjust(rjust) + ": " + str(v) for k, v in sorted(self.items())]
            )
        return self.__class__.__name__ + "()"

    def __dir__(self):
        return list(self.keys())


def mmmg(  # pylint: disable=too-many-locals
    objv_list: Sequence["BaseObjective"],
    x0: Array,  # pylint: disable=invalid-name
    tol: float = 1e-4,
    max_iter: int = 500,
    min_iter: int = 0,
    precond: Callable[[Array], Array] | None = None,
    callback: Callable[[OptimizeResult], None] | None = None,
    calc_objv: bool = False,
) -> OptimizeResult:
    r"""The Majorize-Minimize Memory Gradient (`3MG`) algorithm.

    The `mmmg` (`3MG`) algorithm is a subspace memory-gradient optimization
    algorithm with an explicit step formula based on Majorize-Minimize Quadratic
    approach [2]_.

    Parameters
    ----------
    objv_list : list of `BaseObjective`
        A list of :class:`BaseObjective` objects that each represents
        a `μ ψ(Vx - ω)`. The objectives are summed.
    x0 : array
        The initial point.
    tol : float, optional
        The stopping tolerance. The algorithm stops when the gradient norm is
        below `tol` times the gradient norm at `x0`.
    max_iter : int, optional
        The maximum number of iterations.
    min_iter : int, optional
        The minimum number of iterations.
    precond : callable, optional
        A callable that must implement a preconditioner, that is `Px`. Must be a
        callable with a unique input parameter `x` and unique output like `x`.
    callback : callable, optional
        A function that receive the `OptimizeResult` at the end of each
        iteration.
    calc_objv: boolean, optional
        If True, objective function is computed at each iteration with low
        overhead. False by default. Not used by the algorithm.

    Returns
    -------
    result : OptimizeResult

    References
    ----------
    .. [2] E. Chouzenoux, J. Idier, and S. Moussaoui, “A Majorize-Minimize
       Strategy for Subspace Optimization Applied to Image Restoration,” IEEE
       Trans. on Image Process., vol. 20, no. 6, pp. 1517–1528, Jun. 2011, doi:
       10.1109/TIP.2010.2103083.

    """
    if precond is None:
        precond = lambda x: x
    res = OptimizeResult()

    xp = namespace(x0)
    point = init_point(x0)
    res.x = xp.reshape(point, x0.shape)

    op_points, op_shapes = _init_op_points(objv_list, res.x)
    # The first previous moves are initialized with 0 array. Consequently, the
    # first iterations implementation can be improved, at the cost of if
    # statement.
    move = xp.zeros_like(point)
    op_moves = [xp.zeros_like(op_point) for op_point in op_points]

    with set_calc_objv(objv_list, calc_objv):
        for iteration in range(max_iter + 1):
            # Vectorized gradient
            grad, majors = vect_grad_major(
                objv_list, point, x0.shape, op_points, op_shapes
            )
            res.grad_norm.append(norm(grad))
            res.jac = xp.reshape(grad, x0.shape)
            if calc_objv:
                res.fun = float(lastgv(objv_list))
            res.time.append(time.time())

            if iteration > 0 and callback is not None:
                callback(res)

            # Stopping test
            if converged(res, tol, iteration, min_iter):
                res.success = True
                res.status = 0
                break

            if iteration == max_iter:
                break

            # Memory gradient directions
            new_dir = vect_call(precond, grad, x0.shape)
            directions = xp.concat([-new_dir, move], axis=1)

            # Step by Majorize-Minimize
            op_directions = [
                xp.concat(
                    [-vect_call(objv.operator, new_dir, x0.shape), op_move], axis=1
                )
                for objv, op_move in zip(objv_list, op_moves)
            ]
            norm_mat = sum(
                major(i_op_dir) for major, i_op_dir in zip(majors, op_directions)
            )
            step = -matmul(xp.linalg.pinv(norm_mat), rmatmul(directions, grad))
            move = matmul(directions, step)
            op_moves = [matmul(i_op_dir, step) for i_op_dir in op_directions]

            # update
            point = add(point, move)
            res.x = xp.reshape(point, x0.shape)
            if (iteration + 1) % REFRESH == 0:
                op_points = [vect_call(o.operator, point, x0.shape) for o in objv_list]
            else:
                op_points = [vx + vm for vx, vm in zip(op_points, op_moves)]

            res.diff.append(float(rdot(move, move)))

    close_result(res)

    return res


def mmcg(  # pylint: disable=too-many-locals
    objv_list: Sequence["BaseObjective"],
    x0: Array,  # pylint: disable=invalid-name
    tol: float = 1e-4,
    max_iter: int = 500,
    min_iter: int = 0,
    precond: Callable[[Array], Array] | None = None,
    callback: Callable[[OptimizeResult], None] | None = None,
    calc_objv: bool = False,
) -> OptimizeResult:
    """The Majorize-Minimize Conjugate Gradient (MM-CG) algorithm.

    The MM-CG is a nonlinear conjugate gradient (NL-CG) optimization algorithm
    with an explicit step formula based on Majorize-Minimize Quadratic approach
    [1]_.

    Parameters
    ----------
    objv_list : list of `BaseObjective`
        A list of :class:`BaseObjective` objects that each represents
        a `μ ψ(Vx - ω)`. The objectives are summed.
    x0 : ndarray
        The initial point.
    tol : float, optional
        The stopping tolerance. The algorithm stops when the gradient norm is
        below `tol` times the gradient norm at `x0`.
    max_iter : int, optional
        The maximum number of iterations.
    min_iter : int, optional
        The minimum number of iterations.
    precond : callable, optional
        A callable that must implement a preconditioner, that is `Px`. Must be a
        callable with a unique input parameter `x` and unique output like `x`.
    callback : callable, optional
        A function that receive the `OptimizeResult` at the end of each
        iteration.
    calc_objv: boolean, optional
        If True, objective function is computed at each iteration with low
        overhead. False by default. Not used by the algorithm.

    Returns
    -------
    result : OptimizeResult

    References
    ----------
    .. [1] C. Labat and J. Idier, “Convergence of Conjugate Gradient Methods
       with a Closed-Form Stepsize Formula,” J Optim Theory Appl, p. 18, 2008.
    """
    if precond is None:
        precond = lambda x: x
    res = OptimizeResult()

    xp = namespace(x0)
    point = init_point(x0)
    res.x = xp.reshape(point, x0.shape)

    op_points, op_shapes = _init_op_points(objv_list, res.x)
    # With these values, the first direction is the preconditioned gradient
    sec = xp.zeros_like(point)
    direction = xp.zeros_like(point)
    delta = 1

    with set_calc_objv(objv_list, calc_objv):
        for iteration in range(max_iter + 1):
            # Gradient
            grad, majors = vect_grad_major(
                objv_list, point, x0.shape, op_points, op_shapes
            )
            residual = -grad
            res.grad_norm.append(norm(residual))
            res.jac = xp.reshape(grad, x0.shape)
            if calc_objv:
                res.fun = float(lastgv(objv_list))
            res.time.append(time.time())

            if iteration > 0 and callback is not None:
                callback(res)

            # Stop test
            if converged(res, tol, iteration, min_iter):
                res.success = True
                res.status = 0
                break

            if iteration == max_iter:
                break

            # Conjugate direction. No reset is done, see Shewchuck.
            delta_old = delta
            delta_mid = rdot(residual, sec)
            sec = vect_call(precond, residual, x0.shape)
            delta = rdot(residual, sec)
            if (delta - delta_mid) / delta_old >= 0:
                direction = sec + (delta - delta_mid) / delta_old * direction
            else:
                direction = sec

            # update
            op_direction = [
                vect_call(objv.operator, direction, x0.shape) for objv in objv_list
            ]

            step = rdot(direction, residual) / sum(
                major(i_op_dir) for major, i_op_dir in zip(majors, op_direction)
            )

            move = step * direction
            point = add(point, move)
            res.x = xp.reshape(point, x0.shape)
            if (iteration + 1) % REFRESH == 0:
                op_points = [vect_call(o.operator, point, x0.shape) for o in objv_list]
            else:
                op_points = [vx + step * vd for vx, vd in zip(op_points, op_direction)]

            res.diff.append(float(rdot(move, move)))

    close_result(res)

    return res


def lcg(  # pylint: disable=too-many-locals
    objv_list: Sequence["QuadObjective"],
    x0: Array,  # pylint: disable=invalid-name
    tol: float = 1e-4,
    max_iter: int = 500,
    min_iter: int = 0,
    precond: Callable[[Array], Array] | None = None,
    callback: Callable[[OptimizeResult], None] | None = None,
    calc_objv: bool = False,
    hdot_shape: tuple[int, ...] | None = None,
) -> OptimizeResult:
    """Linear Conjugate Gradient (CG) algorithm.

    Linear Conjugate Gradient optimization algorithm for quadratic objective.

    Parameters
    ----------
    objv_list : list of `QuadObjective`
        A list of :class:`QuadObjective` objects that each represents
        a `½ μ ||Vx - ω||²_B`. The objectives are summed.
    x0 : ndarray
        The initial point.
    precond : callable, optional
        A callable that must implement a preconditioner, that is `Px`. Must be a
        callable with a unique input parameter `x` and unique output like `x`.
    tol : float, optional
        The stopping tolerance. The algorithm stops when the gradient norm is
        below `tol` times the gradient norm at `x0`.
    max_iter : int, optional
        The maximum number of iterations.
    min_iter : int, optional
        The minimum number of iterations.
    callback : callable, optional
        A function that receive the `OptimizeResult` at the end of each
        iteration.
    calc_objv: boolean, optional
        If True, objective function is computed at each iteration with low
        overhead. False by default. Not used by the algorithm.
    hdot_shape : tuple of int, optional
        If x0 is in Fourier space with rfftn, set to shape of x0 in real space
        for correct computation of the objective value. Not used by the
        algorithm. The constant `c = ½ μ ωᵀBω` is then omitted: the objective
        value is `J(x) - c`.

    Returns
    -------
    result : OptimizeResult

    """

    if len(objv_list) == 0:
        raise ValueError("`objv_list` must contain at least one objective")
    if not all(isinstance(objv, QuadObjective) for objv in objv_list):
        raise TypeError("lcg only supports `QuadObjective` objectives")

    def hessian(arr):
        return sum(vect_call(c.hessp, arr, x0.shape) for c in objv_list)

    return _cg(
        hessian,
        sum(qobjv.VtB_data for qobjv in objv_list),
        x0,
        tol=tol,
        max_iter=max_iter,
        min_iter=min_iter,
        precond=precond,
        callback=callback,
        calc_objv=calc_objv,
        constant=sum(c.constant for c in objv_list),
        hdot_shape=hdot_shape,
    )


def pcg(  # pylint: disable=too-many-locals
    normalp: Callable[[Array], Array],
    secondm: Array,
    x0: Array,  # pylint: disable=invalid-name
    tol: float = 1e-4,
    max_iter: int = 500,
    min_iter: int = 0,
    precond: Callable[[Array], Array] | None = None,
    callback: Callable[[OptimizeResult], None] | None = None,
    hdot_shape: tuple[int, ...] | None = None,
) -> OptimizeResult:
    r"""Preconditioned Conjugate Gradient (CG) algorithm.

    Preconditioned Conjugate Gradient for solving SPD linear system

    .. math::
        A x = b

    where :math:`A` is a SPD matrix and :math:`b` a vector. It comes from the
    gradient cancelling of quadratic criterion

    .. math::
        J(x) = \frac{1}{2} x^T A x - x^T b + c.

    Parameters
    ----------
    normalp : callable
        A callable that apply the matrix `A` on a vector `x`. Must accept an
        array and return an array, both of any shape.
    secondm : array
        The second member `b`. Can be of any shape.
    x0 : ndarray
        The initial point.
    precond : callable, optional
        A callable that must implement a preconditioner, that is `Px`. Must be a
        callable with a unique input parameter `x` and unique output like `x`.
    tol : float, optional
        The stopping tolerance. The algorithm stops when the gradient norm is
        below `tol` times the gradient norm at `x0`.
    max_iter : int, optional
        The maximum number of iterations.
    min_iter : int, optional
        The minimum number of iterations.
    callback : callable, optional
        A function that receive the `OptimizeResult` at the end of each
        iteration.
    hdot_shape : shape, optional
        If x0 is in Fourier space with rfftn, set to shape of x0 in real space
        for correct computation of dot product.

    Returns
    -------
    result : OptimizeResult

    Notes
    -----
    This is the same algorithm than `lcg` with a different API.

    The constant `c` is unknown: the objective value is always `J(x) - c`.

    """

    def hessian(arr):
        return vect_call(normalp, arr, x0.shape)

    return _cg(
        hessian,
        secondm,
        x0,
        tol=tol,
        max_iter=max_iter,
        min_iter=min_iter,
        precond=precond,
        callback=callback,
        calc_objv=True,
        constant=0,
        hdot_shape=hdot_shape,
    )


def _cg(  # pylint: disable=too-many-arguments,too-many-locals
    hessian: Callable[[Array], Array],
    secondm: Array,
    x0: Array,  # pylint: disable=invalid-name
    tol: float,
    max_iter: int,
    min_iter: int,
    precond: Callable[[Array], Array] | None,
    callback: Callable[[OptimizeResult], None] | None,
    calc_objv: bool,
    constant: float,
    hdot_shape: tuple[int, ...] | None,
) -> OptimizeResult:
    """Preconditioned conjugate gradient shared by `lcg` and `pcg`.

    `hessian` applies `A` to a column vector and returns a column vector. The
    objective value `½ xᵀAx - xᵀb + c` is computed only if `calc_objv` is True,
    with `c = constant`, or without `c` if `hdot_shape` is given.
    """
    if precond is None:
        precond = lambda x: x
    res = OptimizeResult()

    xp = namespace(x0)
    point = init_point(x0)
    res.x = xp.reshape(point, x0.shape)

    second_member = vect(secondm)

    def value_residual(point, residual):
        aux = -second_member - residual
        if hdot_shape is None:
            return (rdot(point, aux) + constant) / 2
        return (
            hdot(xp.reshape(point, x0.shape), xp.reshape(aux, x0.shape), hdot_shape) / 2
        )

    # Gradient at current x0
    residual = second_member - hessian(point)
    direction = vect_call(precond, residual, x0.shape)
    delta = rdot(residual, direction)

    for iteration in range(max_iter + 1):
        res.grad_norm.append(norm(residual))
        res.jac = -xp.reshape(residual, x0.shape)
        if calc_objv:
            res.fun = float(value_residual(point, residual))
        res.time.append(time.time())

        if iteration > 0 and callback is not None:
            callback(res)

        # Stopping condition
        if delta == 0 or converged(res, tol, iteration, min_iter):
            res.success = True
            res.status = 0
            break

        if iteration == max_iter:
            break

        hessp = hessian(direction)

        # s = rᵀr / dᵀAd
        # Optimal step
        step = delta / rdot(direction, hessp)

        # Descent x^(i+1) = x^(i) + s*d
        move = step * direction
        point = add(point, move)
        res.x = xp.reshape(point, x0.shape)

        res.diff.append(float(rdot(move, move)))

        # r^(i+1) = r^(i) - s * A·d
        if (iteration + 1) % REFRESH == 0:
            residual = second_member - hessian(point)
        else:
            residual = residual - step * hessp

        # Conjugate direction with preconditionner
        secant = vect_call(precond, residual, x0.shape)
        delta_old = delta
        delta = rdot(residual, secant)
        direction = secant + (delta / delta_old) * direction

    close_result(res)

    return res


def hdot(arr1: Array, arr2: Array, inshape: tuple[int, ...]) -> float:
    """Hermitian dot product xᴴc with x and c ∈ ℂ

    If x and c are Fourier transform of vector, compute the complexe dot product
    with hermitian property.

    """
    axis = tuple(range(-len(inshape), 0))
    axis2 = tuple(range(-(len(inshape) - 1), 0))

    xp = namespace(arr1, arr2)
    prod = xp.conj(arr1) * arr2
    dotprod = 2 * xp.sum(prod, axis=axis) - xp.sum(prod[..., 0], axis=axis2)

    if inshape[-1] % 2 == 0:
        dotprod = dotprod - xp.sum(prod[..., -1], axis=axis2)

    return float(xp.real(dotprod))


def init_point(x0: Array) -> Array:  # pylint: disable=invalid-name
    """Return `x0` as a new column vector, of floating type if it is not."""
    return vect(1.0 * x0)


def norm(arr: Array) -> float:
    """Return the Euclidean norm of a column vector."""
    xp = namespace(arr)
    return float(xp.linalg.vector_norm(arr))


def add(point: Array, move: Array) -> Array:
    """Return `point + move` with the type of `point`."""
    xp = namespace(point)
    if xp.isdtype(move.dtype, "complex floating") and xp.isdtype(
        point.dtype, "real floating"
    ):
        raise TypeError("The move is complex: `x0` must be complex")
    return xp.astype(point + move, point.dtype, copy=False)


def close_result(res: OptimizeResult) -> None:
    """Finalize `res` at the end of an optimization algorithm."""
    if res.status == 0:
        res.message = "Stopping conditions reached."
    else:
        res.success = False
        res.status = 1
        res.message = "Maximum number of iterations has been exceeded."
    res.nit = len(res.diff)
    res.njev = res.nit
    res.time = [instant - res.time[0] for instant in res.time]


def converged(res: OptimizeResult, tol: float, iteration: int, min_iter: int) -> bool:
    """Return true if the gradient norm is null, or below `tol` times the
    gradient norm at `x0` after `min_iter` iterations."""
    return res.grad_norm[-1] == 0 or (
        res.grad_norm[-1] < tol * res.grad_norm[0] and iteration >= min_iter
    )


@contextmanager
def set_calc_objv(objv_list: Sequence["BaseObjective"], calc_objv: bool):
    """Set `calc_objv` of objectives and always restore it at the end."""
    previous_flag = [objv.calc_objv for objv in objv_list]
    for objv in objv_list:
        objv.calc_objv = calc_objv
    try:
        yield
    finally:
        for objv, flag in zip(objv_list, previous_flag):
            objv.calc_objv = flag


def vect_call(func: Callable[[Array], Array], point: Array, shape: tuple) -> Array:
    """Call func with point reshaped as shape and return vectorized output"""
    xp = namespace(point)
    return vect(func(xp.reshape(point, shape)))


def _init_op_points(
    objv_list: Sequence["BaseObjective"], point: Array
) -> tuple[list, list]:
    """Return the vectorized `Vx` of objectives, and the shapes of `Vx`."""
    if len(objv_list) == 0:
        raise ValueError("`objv_list` must contain at least one objective")
    outs = [objv.operator(point) for objv in objv_list]
    return [vect(out) for out in outs], [out.shape for out in outs]


def vect_grad_major(
    objv_list: Sequence["BaseObjective"],
    point: Array,
    shape: tuple,
    op_points: list,
    op_shapes: list,
) -> tuple[Array, list]:
    """Return the sum of vectorized gradients and the majors of objectives,
    given the vectorized `Vx` of objectives."""
    xp = namespace(point)
    point = xp.reshape(point, shape)
    grads, majors = zip(
        *(
            objv.grad_major_vx(point, xp.reshape(op_point, op_shape))
            for objv, op_point, op_shape in zip(objv_list, op_points, op_shapes)
        )
    )
    # No in-place sum: arrays returned by objectives must not be modified
    grad = cast(Array, sum(vect(grad) for grad in grads))
    return grad, list(majors)


def lastgv(objv_list: Sequence["BaseObjective"]) -> float:
    """Return the value of objective computed after gradient evaluation"""
    return sum(objv.lastgv for objv in objv_list)


# Not used in the module, only provided for user convenience
def vectorize(shape: tuple) -> Callable:
    """Return a decorator to vectorize input and output given `shape`.

    Suppose you have a function (a gradient typically) that demands an array
    with a specific shape, say (N, M) and return an array with another shape,
    say (P, Q). But you use an algorithm (optimize from scipy for instance) that
    demands vector only of shape (R, ) and (T,). This decorator factory return a
    decorator that do the job conversion

    """

    def decorator(func: Callable[[Array], Array]) -> Callable[[Array], Array]:
        """A decorator to vectorize input and output"""

        @wraps(func)
        def wrapper(arr: Array) -> Array:
            xp = namespace(arr)
            return xp.reshape(func(xp.reshape(arr, shape)), (-1,))

        return wrapper

    return decorator
