Tutorial
========

.. py:currentmodule:: qmm

The toolbox is a small package, ``qmm``, that contains three parts.

- The optimization algorithms, implemented as functions, that minimize

.. math::
   J(x) = \sum_k \mu_k \Psi_k(V_k x - \omega_k).

- The ``Objective`` class that implements

.. math::
   \mu \Psi(V x - \omega)\quad \text{ with }\quad \Psi(u) = \sum_i \varphi(u_i)

where :math:`u` is a vector and :math:`\varphi` a scalar function.

- The ``Loss`` class that implements :math:`\varphi`.


Operators
---------

The first thing to do is to implement the forward operator :math:`V` and its
adjoint :math:`V^T`. The user is in charge of them. They are callables: Python
functions or methods of objects.

.. code-block:: python

   def forward(array):
       # ...
       # do computation
       # ...
       return out  # An array or a list of array

   def adjoint(out):
       # ...
       # do computation
       # ...
       return array

The forward operator must accept an array :math:`x`, of any shape, as unique
parameter. To pass other parameters, use `partial
<https://docs.python.org/3/library/functools.html#functools.partial>`_ from the
``functools`` module of the standard library, or object-oriented programming.
The output of the forward operator must be

* an array of any shape,
* or a list of arrays (of any shape also).

Consequently, the adjoint operator must accept an array or a list of arrays as
parameter, and returns a unique array, of any shape, as output. These arrays are
NumPy arrays, or arrays of another library, see :ref:`other-libraries`.

.. note::

   The list of array allows mixed operators, like combination of data
   observation models, and requires ``data`` as a list of array. For multiple
   regularization, use one objective for each output.

   Everything is internally vectorized. Therefore, the use of list of array
   implies memory copies of arrays.

The adjoint must be exact. Otherwise the gradient is wrong, and so is the
result, without any warning. Check it with the dot test :math:`\langle V x, e
\rangle = \langle x, V^T e \rangle` on random arrays

.. code-block:: python

   rng = np.random.default_rng()
   x = rng.standard_normal(shape)
   e = rng.standard_normal(np.shape(forward(x)))
   assert np.isclose(np.vdot(forward(x), e), np.vdot(x, adjoint(e)))

Losses
------

The second step is to instantiate loss function :math:`\varphi`, :class:`Huber`
for instance

.. code-block:: python

   from qmm import Huber, Objective, QuadObjective, mmmg
   phi = Huber(delta=10)

Several losses are implemented, see :doc:`Background <background>` and the
:doc:`qmm <qmm>` module.

Objectives
----------

Then, an :class:`Objective` :math:`\mu \Psi(Vx)` named ``prior`` can be
instantiated

.. code-block:: python

   prior = Objective(forward, adjoint, phi, hyper=0.01)

If a quadratic objective like :math:`\frac{1}{2} \|y - H x\|_2^2` is needed, the
specific class :class:`QuadObjective` can be used

.. code-block:: python

   data_adeq = QuadObjective(H, Ht, data=data)

.. note::

   In the example above, for the data term, the hyperparameter is :math:`\mu =
   1` by default and the data are not 0. For the prior term, the data are 0 by
   default and the hyperparameter is set to 0.01.

Optimization algorithms
-----------------------

Then you can run the algorithm, :func:`mmmg` for instance,

.. code:: python

   result = mmmg([data_adeq, prior], init, max_iter=200)

where the list :code:`[data_adeq, prior]` means that the two objective functions
are summed. The output `result` is an instance of :class:`OptimizeResult`: the
solution is ``result.x`` and ``result.success`` tells if the algorithm has
converged. The algorithm stops when the gradient norm is below ``tol`` times
its value at ``init``, or after ``max_iter`` iterations. Use ``calc_objv=True``
to get the objective values in ``result.objv_val``.

.. note::

   :class:`BaseObjective` can be summed returning a :class:`MixedObjective` that
   behave like a list with additional functionalities. The above is equivalent
   to

   .. code-block:: python

      fun = data_adeq + prior
      result = mmmg(fun, init, max_iter=200)

Two algorithms are proposed:

- :func:`mmcg` that implements a Polak-Ribière Conjugate Gradient.
- :func:`mmmg` that implements a subspace by Memory-Gradient with 2D step (that,
  therefore, include the conjugacy parameter).

Both algorithms compute the 1D or 2D step with a closed-form formula, by
quadratic Majorization-Minimization.

In addition, a linear conjugate gradient :func:`lcg` is implemented for
quadratic objectives, and :func:`pcg` is the same algorithm for a linear system
given by the user.

.. _other-libraries:

PyTorch, JAX, CuPy and GPU
--------------------------

Q-MM computes with the library of the arrays it receives, if this library
follows the `array API standard <https://data-apis.org/array-api/latest/>`_.
There is no option to set: give ``x0``, ``data`` and operators of the same
library, on the same device. For instance, with PyTorch on a GPU,

.. code-block:: python

   import torch
   from qmm import Huber, Objective, QuadObjective, mmmg

   data = torch.as_tensor(data, device="cuda")

   def diff(x):
       return torch.diff(x)

   def diff_t(e):
       zero = e.new_zeros(1)
       return torch.cat([zero, e]) - torch.cat([e, zero])

   # Denoising
   fidelity = QuadObjective(lambda x: x, lambda e: e, data=data)
   prior = Objective(diff, diff_t, Huber(delta=0.1), hyper=2)
   result = mmmg([fidelity, prior], torch.zeros_like(data))

``result.x`` is then a tensor on the GPU.

.. note::

   - ``result.x`` has the type of ``x0``. In single precision, the default of
     PyTorch and JAX, a small ``tol`` may be out of reach.
   - Each iteration copies a few numbers to the CPU, for the stopping test and
     the values of ``result``. With small arrays, the time is spent launching
     GPU operations.
   - The cost of an iteration comes by far from the operators and the array
     library, not from Q-MM itself. The algorithms can't be compiled as a whole
     by ``jax.jit``, but the operators can.
   - A custom loss or objective works with the libraries of the functions that it
     calls.
