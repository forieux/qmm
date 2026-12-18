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

"""Tests of the solvers with arrays of other libraries than NumPy.

A library that is not installed is skipped.
"""

# pylint: disable=invalid-name,redefined-outer-name,missing-function-docstring

import array_api_compat
import array_api_compat.numpy as numpy_xp
import numpy as np
import pytest

import qmm

N = 40
LIBRARIES = ["numpy", "torch", "jax.numpy"]
LOSSES = [
    qmm.Square(),
    qmm.Huber(0.5),
    qmm.Hyperbolic(0.5),
    qmm.HebertLeahy(0.5),
    qmm.GemanMcClure(0.5),
    qmm.TruncSquareApprox(0.5),
]


def to_numpy(arr):
    """Copy any array to NumPy, with the buffer or DLPack protocols."""
    return np.array(arr.tolist()) if hasattr(arr, "tolist") else np.asarray(arr)


def name_of(param):
    return getattr(param, "__name__", type(param).__name__)


@pytest.fixture(params=LIBRARIES)
def xp(request):
    """The array API namespace of a library, in double precision."""
    module = pytest.importorskip(request.param)
    if request.param == "jax.numpy":
        pytest.importorskip("jax").config.update("jax_enable_x64", True)
    return array_api_compat.array_namespace(module.asarray([1.0]))


class Problem:
    """The same inverse problem for any library."""

    def __init__(self, xp, dtype="float64"):
        rng = np.random.default_rng(0)
        self.xp = xp
        mat, data = rng.standard_normal((60, N)), rng.standard_normal(60)
        if dtype.startswith("complex"):
            mat = mat + 1j * rng.standard_normal((60, N))
        self.dtype = getattr(xp, dtype)
        self.mat = xp.asarray(mat.tolist(), dtype=self.dtype)
        self.data = xp.asarray(data.tolist(), dtype=self.dtype)
        self.x0 = xp.zeros(N, dtype=self.dtype)

    def forward(self, x):
        return self.mat @ x

    def adjoint(self, e):
        mat = self.mat
        if self.xp.isdtype(mat.dtype, "complex floating"):
            mat = self.xp.conj(mat)
        return mat.T @ e

    def diff(self, x):
        return x[1:] - x[:-1]

    def diff_t(self, e):
        zero = self.xp.zeros(1, dtype=e.dtype)
        return self.xp.concat([zero, e]) - self.xp.concat([e, zero])

    def fidelity(self, **kwargs):
        return qmm.QuadObjective(self.forward, self.adjoint, data=self.data, **kwargs)

    def smooth(self):
        return qmm.QuadObjective(self.diff, self.diff_t, hyper=2.0)


def check(res, ref, xp, dtype, tol=1e-9):
    """Same iterations than NumPy, with arrays of the library and Python floats."""
    assert array_api_compat.array_namespace(res.x, res.jac) is xp
    assert res.x.dtype == res.jac.dtype == getattr(xp, dtype)
    assert res.x.shape == (N,)
    for name in ("grad_norm", "diff", "objv_val", "time"):
        assert all(type(value) is float for value in getattr(res, name))
    assert res.nit == ref.nit
    assert res.success == ref.success
    assert np.allclose(res.objv_val, ref.objv_val, rtol=tol, atol=tol)
    assert np.allclose(to_numpy(res.x), to_numpy(ref.x), rtol=tol, atol=tol)


@pytest.mark.parametrize("solver", [qmm.mmmg, qmm.mmcg], ids=name_of)
@pytest.mark.parametrize("loss", LOSSES, ids=name_of)
def test_mm_has_the_iterates_of_numpy(solver, loss, xp):
    def run(xp):
        pb = Problem(xp)
        objv = pb.fidelity() + qmm.Objective(pb.diff, pb.diff_t, loss, hyper=2.0)
        objv += qmm.Vmin(-0.1, hyper=3.0)
        objv += qmm.Vmax(0.1, hyper=3.0)
        return solver(objv, pb.x0, max_iter=15, tol=0, calc_objv=True)

    check(run(xp), run(numpy_xp), xp, "float64")


@pytest.mark.parametrize("solver", [qmm.mmmg, qmm.mmcg, qmm.lcg], ids=name_of)
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_quadratic_has_the_iterates_of_numpy(solver, dtype, xp):
    def run(xp):
        pb = Problem(xp, dtype)
        objv = [pb.fidelity(invcovp=lambda e: 2 * e), pb.smooth()]
        return solver(objv, pb.x0, max_iter=15, tol=0, calc_objv=True)

    check(run(xp), run(numpy_xp), xp, dtype)


@pytest.mark.parametrize("solver", [qmm.mmmg, qmm.mmcg, qmm.lcg], ids=name_of)
def test_single_precision_is_kept(solver, xp):
    pb = Problem(xp, "float32")
    res = solver([pb.fidelity(), pb.smooth()], pb.x0, tol=1e-3, calc_objv=True)
    assert res.success
    assert res.x.dtype == res.jac.dtype == xp.float32


@pytest.mark.parametrize("solver", [qmm.mmmg, qmm.mmcg], ids=name_of)
def test_list_of_data(solver, xp):
    def run(xp):
        pb = Problem(xp)
        objv = qmm.Objective(
            lambda x: [pb.forward(x), x],
            lambda out: pb.adjoint(out[0]) + out[1],
            qmm.Huber(0.5),
            data=[pb.data, pb.x0],
        )
        return solver([objv], pb.x0, max_iter=15, tol=0, calc_objv=True)

    check(run(xp), run(numpy_xp), xp, "float64")


def test_pcg(xp):
    def run(xp):
        pb = Problem(xp)
        return qmm.pcg(
            lambda x: pb.adjoint(pb.forward(x)),
            pb.adjoint(pb.data),
            pb.x0,
            max_iter=15,
            tol=0,
        )

    check(run(xp), run(numpy_xp), xp, "float64")


def test_hdot(xp):
    left, right = np.random.default_rng(0).standard_normal((2, 6, 8))
    spectra = [
        xp.asarray(np.fft.rfftn(arr, norm="ortho").tolist(), dtype=xp.complex128)
        for arr in (left, right)
    ]
    assert qmm.solvers.hdot(*spectra, (6, 8)) == pytest.approx(np.sum(left * right))


@pytest.mark.parametrize("loss", LOSSES, ids=name_of)
def test_loss_gr_coeffs_at_zero(loss, xp):
    coeffs = loss.gr_coeffs(xp.asarray([0.0, 1.0], dtype=xp.float64))
    assert float(coeffs[0]) == pytest.approx(loss.inf)
    assert float(coeffs[1]) == pytest.approx(float(loss.gradient(np.float64(1.0))))


@pytest.mark.parametrize("solver", [qmm.mmmg, qmm.mmcg], ids=name_of)
def test_iterates_are_not_modified(solver, xp):
    """A callback can store `res.x` without copy."""
    pb = Problem(xp)
    points, copies = [], []

    def callback(res):
        points.append(res.x)
        copies.append(to_numpy(res.x))

    solver([pb.fidelity()], pb.x0, max_iter=5, tol=0, callback=callback)
    for point, copy in zip(points, copies):
        assert np.array_equal(to_numpy(point), copy)


@pytest.mark.parametrize("solver", [qmm.mmmg, qmm.mmcg, qmm.lcg], ids=name_of)
@pytest.mark.parametrize("dtype", ["int64", "float32"])
def test_x0_is_not_modified(solver, dtype, xp):
    """Without data, the solution is 0 and integers become floats."""
    x0 = xp.asarray([3, 2, 1], dtype=getattr(xp, dtype))
    res = solver([qmm.QuadObjective(lambda x: 2 * x, lambda e: 2 * e)], x0)
    assert x0.tolist() == [3, 2, 1]
    assert xp.isdtype(res.x.dtype, "real floating")
    assert dtype == "int64" or res.x.dtype == xp.float32
    assert np.allclose(to_numpy(res.x), 0, atol=1e-5)
    assert (
        solver(
            [qmm.Vmin(0.0, 1.0)]
            if solver is not qmm.lcg
            else [qmm.QuadObjective(lambda x: x, lambda e: e)],
            x0,
            max_iter=0,
        ).x
        is not x0
    )


def test_complex_gradient_needs_a_complex_x0():
    pb = Problem(numpy_xp, "complex128")
    with pytest.raises(TypeError, match="`x0` must be complex"):
        qmm.mmmg([pb.fidelity()], np.zeros(N))


@pytest.mark.parametrize(
    ("xp", "make"),
    [("jax.numpy", qmm.JaxLoss), ("torch", qmm.TorchLoss)],
    indirect=["xp"],
    ids=["JaxLoss", "TorchLoss"],
)
def test_autodiff_loss_is_like_the_loss_it_writes(xp, make):
    """A loss from the formula of `Hyperbolic` has its values and iterates."""
    delta = 0.5
    loss = make(lambda u: delta**2 * (xp.sqrt(1 + u**2 / delta**2) - 1))
    ref = qmm.Hyperbolic(delta)
    point = xp.linspace(-3.0, 3.0, 13, dtype=xp.float64)
    assert loss.inf == pytest.approx(ref.inf)
    for name in ("value", "gradient", "gr_coeffs"):
        out, expected = getattr(loss, name)(point), getattr(ref, name)(point)
        assert np.allclose(to_numpy(out), to_numpy(expected))

    def run(loss):
        pb = Problem(xp)
        objv = pb.fidelity() + qmm.Objective(pb.diff, pb.diff_t, loss, hyper=2.0)
        return qmm.mmmg(objv, pb.x0, max_iter=15, tol=0, calc_objv=True)

    check(run(loss), run(ref), xp, "float64")
