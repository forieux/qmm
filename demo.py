#!/usr/bin/env python3

# pylint: disable=invalid-name

import time

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore
import numpy.linalg as la
import scipy.optimize
from scipy.datasets import ascent
from scipy.signal import fftconvolve

import qmm  # type: ignore

imag = ascent()

# %% Forward model
ir = np.ones((5, 5)) / 25


def forward(x):
    """The convolution `Hx`, without boundary hypothesis"""
    return fftconvolve(x, ir, mode="valid")


def adjoint(e):
    """The adjoint `Hᵀe`"""
    return fftconvolve(e, ir[::-1, ::-1], mode="full")


# %% Simulated data
data = forward(imag)
data += np.random.default_rng().standard_normal(data.shape)
init = adjoint(data)

# %% Regularization


def diff(axis):
    """The first-order differences `D` along `axis`, and the adjoint `Dᵀ`"""
    return (
        lambda x: np.diff(x, axis=axis),
        lambda e: -np.diff(e, axis=axis, prepend=0, append=0),
    )


loss = qmm.HebertLeahy(delta=10)

# %% Objectives definition
data_adeq = qmm.QuadObjective(forward, adjoint, data=data)
priorr_adeq = qmm.Objective(*diff(axis=0), loss, hyper=0.5)
priorc_adeq = qmm.Objective(*diff(axis=1), loss, hyper=0.5)

# %% Optimization
crit = data_adeq + priorr_adeq + priorc_adeq
res = qmm.mmmg(crit, init, max_iter=300, tol=1e-4)

# %% Scipy
critv = qmm.vectorize(init.shape)(crit)
jacv = qmm.vectorize(init.shape)(crit.gradient)

# def critv(arr):
#     return np.reshape(crit(arr.reshape(init.shape)), (-1,))
#
# def jacv(arr):
#     return np.reshape(crit.gradient(arr.reshape(init.shape)), (-1,))


def callback(xk):
    scipy_res_norm.append(la.norm(jacv(xk)))
    scipy_time.append(time.time())


scipy_res_norm = [la.norm(jacv(init))]
scipy_time = [time.time()]
scipy_res = scipy.optimize.minimize(
    critv,
    x0=init.ravel(),
    method="CG",
    jac=jacv,
    options={"maxiter": 300, "gtol": 5e-5},
    callback=callback,
)

scipy_time = np.asarray(scipy_time) - scipy_time[0]

# %% Plot
plt.figure(1)
plt.clf()
plt.subplot(2, 2, 1)
plt.imshow(imag, vmin=imag.min(), vmax=imag.max())
plt.axis([50, 250, 450, 250])
plt.axis("off")
plt.title("Original")
plt.subplot(2, 2, 2)
plt.imshow(data, vmin=imag.min(), vmax=imag.max())
plt.axis([50, 250, 450, 250])
plt.axis("off")
plt.title("Data")
plt.subplot(2, 2, 3)
plt.imshow(res.x, vmin=imag.min(), vmax=imag.max())
plt.axis([50, 250, 450, 250])
plt.axis("off")
plt.title("Restored (Hebert & Leahy)")
plt.subplot(2, 2, 4)
plt.semilogy(res.time, res.grad_norm, ".-", label="QMM")
plt.semilogy(scipy_time, scipy_res_norm, ".-", label="Scipy 'CG'")
plt.grid("on")
plt.xlabel("Time [s]")
plt.title("Gradient norm")
plt.legend()
plt.tight_layout()
plt.show()
