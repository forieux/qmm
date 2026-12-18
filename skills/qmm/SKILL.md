---
name: qmm
description: Solve regularized inverse problems with the Q-MM Python library (`qmm`), which minimizes J(x) = Σₖ μₖ ψₖ(Vₖx − ωₖ) by quadratic Majorize-Minimize. Use when code imports `qmm`, or when a task asks to deconvolve, denoise or restore a signal or image with an edge-preserving penalty (Huber, Hyperbolic, Geman & McClure…) and a linear forward model.
license: GPL-3.0-or-later
metadata:
  author: François Orieux
  repository: https://github.com/forieux/qmm
---

# Q-MM

`qmm` minimizes a sum of objectives `μ ψ(Vx − ω)`, where `V` is a linear operator, `ω` the
data, `μ` a weight and `ψ(u) = Σᵢ φ(uᵢ)` a loss. The solvers compute the step in closed
form: there is no line search and no step size to tune. The arrays can come from
NumPy, PyTorch, JAX or CuPy (`pip install qmm` installs NumPy). The signatures and docstrings are the reference: read them with
`help(qmm.mmmg)`, `help(qmm.Objective)`, … for the installed version.

## Steps

1. **Write the model as a sum.** Name each term `μₖ ψₖ(Vₖx − ωₖ)`: one data term (usually
   `½‖y − Hx‖²`) and one term per regularizer (usually `μ Σ φ(Dx)` with `D` a difference
   operator, one term per axis). Done when every term has its `V`, `ω` (or 0), `φ` and `μ`.

2. **Implement each `V` and its adjoint `Vᵀ`** as two callables. `V` takes an array of the
   shape of `x` and returns an array of any shape. `Vᵀ` takes that output and returns an
   array of the shape of `x`. For first-order differences on one axis, `V` is
   `np.diff(x, axis=axis)` and `Vᵀ` is `-np.diff(e, axis=axis, prepend=0, append=0)`. Done
   when the **dot test** passes for every operator:

   ```python
   rng = np.random.default_rng()
   x = rng.standard_normal(shape)
   e = rng.standard_normal(np.shape(forward(x)))
   assert np.isclose(np.vdot(forward(x), e), np.vdot(x, adjoint(e)))
   ```

   An inexact adjoint gives a wrong gradient: the solver runs but returns a wrong `x`.

3. **Build the objectives.**
   - Quadratic term `½ μ ‖Vx − ω‖²_B`: `qmm.QuadObjective(V, Vt, data=y, hyper=1)`. Pass
     `hessp=` if `VᵀV` has a cheaper form (a Fourier-domain product for a convolution), and
     `invcovp=` to apply a metric `B`.
   - Other term: `qmm.Objective(V, Vt, loss, data=None, hyper=mu)`, `data=None` meaning
     `ω = 0`.
   - Soft bounds: `qmm.Vmin(vmin, hyper)` and `qmm.Vmax(vmax, hyper)` add
     `½ μ ‖min(x − m, 0)‖²` and `½ μ ‖max(x − M, 0)‖²`. They are penalties: `x` can still
     cross the bound, less with a larger `hyper`.
   - Sum them with `+`, or pass a list: `crit = data_term + prior_r + prior_c`.

4. **Run a solver** with an initial point of the shape of `x`, for example `Vᵀy` or zeros.

   ```python
   res = qmm.mmmg(crit, x0, tol=1e-4, max_iter=500)
   ```

   Done when `res.success` is `True`. Otherwise `res.message` gives the reason: raise
   `max_iter`, or check the dot test and the loss conditions.

5. **Read the result.** `res.x` is the minimizer, with the shape of `x0`. `res.grad_norm`
   and `res.time` have one value per iterate, from `x0` included. Pass `calc_objv=True` to
   get the objective values in `res.objv_val` (`res.fun` is the last one). `crit(x)` gives
   `J(x)` and `crit.gradient(x)` gives `∇J(x)`.

## Choosing

**Solver.**

| Solver                              | Use for                                                         |
|-------------------------------------|-----------------------------------------------------------------|
| `mmmg(objv_list, x0, …)`            | default; 3MG, 2D subspace step                                  |
| `mmcg(objv_list, x0, …)`            | less memory; nonlinear conjugate gradient                       |
| `lcg(objv_list, x0, …)`             | only `QuadObjective` terms; exact linear conjugate gradient    |
| `pcg(normalp, secondm, x0, …)`      | a linear system `Ax = b` given as a callable `A` and an array `b` |

All take `tol`, `max_iter`, `min_iter`, `precond` (a callable `x ↦ Px`) and `callback`
(called with the `OptimizeResult` after each update). `tol` is relative: the solver stops
when ‖∇J(x)‖ < `tol`·‖∇J(x0)‖.

**Loss `φ`.** `delta` is the threshold between the quadratic and the robust behavior, in
the units of `Vx − ω`: take it near the amplitude of the edges to keep.

| Loss                       | φ(u)                          | Convex | Coercive |
|----------------------------|-------------------------------|--------|----------|
| `Square()`                 | u²/2                          | yes    | yes      |
| `Huber(delta)`             | u²/2, then linear past δ      | yes    | yes      |
| `Hyperbolic(delta)`        | δ²(√(1 + u²/δ²) − 1)          | yes    | yes      |
| `HebertLeahy(delta)`       | log(1 + u²/δ²)                | no     | yes      |
| `GemanMcClure(delta)`      | u²/(2δ² + u²)                 | no     | no       |
| `TruncSquareApprox(delta)` | 1 − exp(−u²/(2δ²))            | no     | no       |

With a convex loss, J is convex and any minimizer the solver finds is global. With the
others, the result depends on `x0`. A custom loss subclasses `qmm.Loss`: implement `value` and
`gradient`, and pass `inf = lim φ'(u)/u at 0` to `super().__init__`. `φ` must be even,
differentiable, with `φ(√·)` concave and `0 < φ'(u)/u < ∞`. With JAX or PyTorch arrays,
`qmm.JaxLoss(phi)` or `qmm.TorchLoss(phi)` only need `phi`, written with `jax.numpy` or `torch`.

**`μ` (`hyper`).** It weights a term against the data term. It is read-only: create a new
objective to change it. Scan it on a log scale and judge the result.

## Example: 1D deconvolution with edge-preserving penalty

```python
import numpy as np
import qmm

rng = np.random.default_rng(0)
truth = np.repeat(rng.standard_normal(8), 32)  # piecewise constant, 256 samples
ir = np.ones(9) / 9

def forward(x):
    return np.convolve(x, ir, mode="valid")

def adjoint(e):
    return np.convolve(e, ir[::-1], mode="full")

data = forward(truth) + 0.05 * rng.standard_normal(truth.size - ir.size + 1)

def diff_adjoint(e):
    return -np.diff(e, prepend=0, append=0)

crit = qmm.QuadObjective(forward, adjoint, data=data) + qmm.Objective(
    np.diff, diff_adjoint, qmm.Huber(delta=0.1), hyper=0.1
)
res = qmm.mmmg(crit, adjoint(data), max_iter=1000)
assert res.success, res.message
```

## Pitfalls

- An operator that returns a list of arrays needs `data` as a list of arrays of the same
  shapes, and an adjoint that takes that list. Without data, write one objective per
  output.
- `Objective` needs a real residual `Vx − ω`. For complex variables, use `QuadObjective`
  with an adjoint that applies the conjugate transpose, and `lcg`, `mmmg` or `mmcg`.
- `x0`, `data` and the operators must use the same array library and device. For a GPU, put
  them all on it: the solvers have no option for that. `res.x` has the type of `x0`, and a
  small `tol` may be out of reach in single precision.
- Assigning `res.fun = v` appends to `res.objv_val`.
- A custom objective subclasses `qmm.BaseObjective` and implements `operator`, `value`,
  `gradient` and `norm_mat_major`. See the "How to extend" page of the documentation.

Documentation: https://qmm.readthedocs.io/en/stable/
