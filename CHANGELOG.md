# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-18

### Added
- The algorithms, objectives and losses accept arrays of any library that
  follows the array API standard (PyTorch, JAX, CuPy...), on CPU or GPU, with
  `array-api-compat` as a new dependency. NumPy remains a dependency.
- `JaxLoss` and `TorchLoss`, losses given by their value, with the derivative
  and `inf` computed by automatic differentiation.
- `BaseObjective.grad_major_vx`, called by `mmmg` and `mmcg` with `Vx` updated
  by linearity. `Objective` and `QuadObjective` without `hessp` use it, and `V`
  is applied once per iteration instead of twice.

### Removed
- Support of Python before 3.12 and NumPy before 1.26.
- The `qmm.operators` module (`Conv2`, `Diff`, `ir2fr`, `dft2`...), not used by
  the algorithms. `demo.py` has examples of operators as plain functions. Use
  `aljabr` instead.

### Changed
- `OptimizeResult.x` is a new array at each iteration instead of an array
  updated in place. `grad_norm`, `diff` and `objv_val` contain Python floats.
- A real `x0` with a complex gradient raises a `TypeError` with a clear message.
- In subclasses of `Objective` or `QuadObjective`, `mmmg` and `mmcg` ignore an
  override of `gradient` or `grad_major`: override `grad_major_vx`.
- The code of `qmm/qmm.py` is split in `qmm/losses.py`, `qmm/objectives.py` and
  `qmm/solvers.py`. `import qmm` and `from qmm import qmm` give the same public
  names as before.
- The build backend is `uv_build` instead of `poetry-core`, and `uv.lock`
  is tracked. `uv sync` installs the development environment.

### Fixed
- `QuadObjective.value` was wrong, without error, if `adjoint` returns an array
  of another shape than `x`. The solvers were not affected.

## [0.20.2] - 2026-12-14

### Fixed
- Documentation cleanup.
- add missing files

## [0.20.1] - 2026-12-14

### Added
- `llms.txt` on the documentation site, and an agent skill in
  `skills/qmm/SKILL.md` for AI agents that use the library. The repository is
  also a Claude Code plugin marketplace.

## [0.20.0] - 2026-12-14

The `OMG` release : Fix a critical bug on the majorante...

Also various optimization, fix, clean up...

### Added
- Test suite and GitHub Actions CI, with ruff.
- `BaseObjective.grad_major` returns the gradient and the major, and `mmmg`
  and `mmcg` use it. `Objective` applies `V` twice per iteration instead of
  three times.

### Changed
- `hyper` is read-only for all objectives.
- `MixedObjective + objective` returns a new instance instead of updating the
  left operand. `+=` to update in place.
- Operators returning a list require `data` as a list with `mmmg` and `mmcg`.
- `QuadObjective.gradient` calls `hessp` once instead of twice.
- `OptimizeResult` is consistent for all solvers: `nit` counts updates of `x`,
  `grad_norm`, `time` and `objv_val` include `x0`, and `jac` and `fun` are at
  the final `x`.
- `objv_val` is empty and `fun` is `None` if `calc_objv` is `False`.
- In `callback`, `res.x` has the shape of `x0` and all attributes are up to
  date.
- Require Python 3.9 or later.
- `Loss.gr_sup` and `Loss.gy_sup` raise `NotImplementedError` by default.
- `tol` is relative: the solvers stop when the gradient norm is below `tol`
  times the gradient norm at `x0`, instead of `x0.size * tol`.
- `lcg` and `pcg` use the gradient norm in `grad_norm` and in the stopping
  test, instead of the norm given by the preconditioner.
- `val_grad` of `Objective`, `QuadObjective` and `MixedObjective` applies `V`
  once instead of twice.
- Package metadata use `[project]`

### Fixed
- Type hints, now checked with mypy in CI.
- `mmmg` and `mmcg` majorant ignored `hyper` and `invcovp`.
- `mmcg` never reported convergence.
- `Vmin` and `Vmax` crashed `mmmg` and gave a wrong majorant with `mmcg`.
- `operators.Conv2` was shifted and wrapped instead of a "valid" convolution.
- Objective values and `mmmg`/`mmcg` steps were wrong with complex variables.
  `Objective` still requires a real residual `Vx - ω`.
- `lcg` and `pcg` documentation of `hdot_shape` and of the objective value.
- `a + (b + c)` was nested and crashed solvers. `sum()` and `+=` with objectives
  now work.
- Summing gradients modified the array returned by the first objective.
- `diff` was not `||x_{k+1} - x_k||²`.
- Crash with `max_iter=0` or integer `x0`, and NaN when starting on the solution.
- `calc_objv` was not restored on exception.
- `Loss.gr_coeffs` truncated integer inputs.
- `Huber.gr_sup` did not match its documentation.
- Read the Docs build.
- Type hints of arguments with `None` as default are `Optional`.
- Documentation clean up and update.

## [0.19.0] - 2026-01-30

### Changed
- Fix ascent bug
- Update numpy

## [0.18.2] - 2024-07-17

### Changed
- Fix hdot call

## [0.18.1] - 2024-07-16

### Changed
- Fix value_residual for pcg

## [0.18.0] - 2024-07-15

### Changed
- Fix objective value computation if variable are complex.
- If variable are from Fourier transform with real input and hermitian property
  (see np.fft.rfftn), can use custom `hdot` function.

## [0.17.0] - 2024-07-13

### Changed
- Add GY and GR sup when available.
- Add sup for Huber.

## [0.16.0] - 2024-07-12

### Changed
- Add `val_grad` methods to objective.

## [0.15.0] - 2024-07-04

### Changed
- Update python version compatibility.

## [0.14.1] - 2023-06-06

### Fixed
- Remove a `print("here")`.
- Small docstring typo fix.

### Changed
- Rename `calc_fun` to `calc_objv`.
- Add `calc_objv` argument to lcg.
- Fix `lcg` second member update.

## [0.13.1] - 2022-09-12

### Fixed
- Fix `pcg` exposition.

### Changed
- Add docstring for pcg.

## [0.13.0] - 2022-09-12

### Changed
- Remove `calc_fun` for `lcg` since the overhead is very small

### Added
- Add `pcg`, similar to `lcg` with a differente API.

## [0.12.1] - 2022-06-20

### Changed
- Docstring and documentation fixes.
- Update to maximum 3.11 python verion.

## [0.12.0] - 2022-03-21

### Added
- The list of data feature has been factorized in a 'Stacked' class.
- QuadObjective computes lazily the second term and the constant.

### Changed
- Docstring and documentation fixes.

## [0.11.0] - 2021-12-10

### Added
- Add the Geman and Yang coefficients

### Changed
- Small fix and refactoring

## [0.10.0] - 2021-12-08

### Changed
- Docstring corrections.
- Inverse covariance fix.
- Constant computation fix in QuadObjective.

## [0.9.0] - 2021-11-30

### Changed
- Fix `fun` calc in linear CG (lcg)
- Fix `fun` attr in OptimizeResult
- Clean OptimizeResult to remove unused fields
- Fix step for real to complex operators
- Use abs() before square to avoid complex casting
- Fix sectioning in documentation

## [0.8.0] - 2021-11-06

### Changed
- Refactor '_vect' as 'vect' and add 'vectorize' decorator.
- Refactor 'metric' array to 'invcov' as callable.
- Update demo and image illustration.
- Fix pyproject.toml for pylint.

## [0.7.0] - 2021-04-29

### Added
- Add preconditioner to 3MG.

### Changed
- Better typing and some typo correction.

## [0.5.0] - 2021-04-10

### Added
- Add *MixedObjective* class, a list-like object that represent the sum of
  objectives. Support "+" operartor.
- *Objective* support "+" operator and returns a *MixedObjective*.
- *BaseObjective* have *lastv* attribute that return the last computed objective
  value.
- *BaseObjective* have a *name* string attribute.
- Add a CHANGELOG.md file.

### Changed
- rename *lastv* to *lastgv*.
- rename *calc_objv* to *calc_fun*
- rename *init* to *x0* like in scipy.

## [0.4.0] - 2021-04-07

### Added
- add *lastv* attribut to *BaseObjv* that equals to the objective value after
  last gradient evaluation.
- add *calc_objv* flag to compute criterion value with low overhead.
- add a *callback* function to optimization algorithms.

### Changed
- rename *Criterion* to *Objective*.
- rename *Potential* to *Loss*.
