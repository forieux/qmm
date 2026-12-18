How to extend Q-MM
==================

To extend Q-MM you must subclass :class:`qmm.BaseObjective` or
:class:`qmm.Loss`. Then :func:`qmm.mmmg` and :func:`qmm.mmcg` should work as
expected.

Objectives
----------

A subclass of :class:`qmm.BaseObjective` must implement ``operator``, ``value``,
``gradient`` and ``norm_mat_major``.

.. code-block:: python

   class Tikhonov(qmm.BaseObjective):
       """The objective `½ μ ||x||²`."""

       def operator(self, point):
           return point

       def value(self, point):
           return self.hyper * np.sum(point ** 2) / 2

       def gradient(self, point):
           if self.calc_objv:
               self.lastgv = self.value(point)
           return self.hyper * point

       def norm_mat_major(self, vecs, point):
           return self.hyper * vecs.T @ vecs

   res = qmm.mmmg([data_adeq, Tikhonov(hyper=0.1)], init)

- ``operator`` must be linear and return an array, not a list.
- ``gradient`` must set ``lastgv`` if ``calc_objv`` is true. If not, the objective
  values in :class:`qmm.OptimizeResult` will be wrong.
- ``grad_major`` and ``val_grad`` are optional. Override them to share
  computations, like :math:`Vx - \omega`, between ``gradient`` and
  ``norm_mat_major``, or between ``value`` and ``gradient``.
- :func:`qmm.mmmg` and :func:`qmm.mmcg` call ``grad_major_vx(point, Vx)`` once
  per iteration, with :math:`Vx` updated by linearity. Override it to save the
  application of :math:`V`. By default, it ignores ``Vx`` and calls
  ``grad_major``.
- In a subclass of :class:`qmm.Objective` or :class:`qmm.QuadObjective`, the
  solvers call ``grad_major_vx``: overriding ``gradient`` or ``grad_major`` only
  has no effect on them.

Losses
------

A subclass of :class:`qmm.Loss` must implement ``value`` and ``gradient``, and
must give :math:`\lim_{u \to 0} \dot{\varphi}(u) / u` as ``inf`` argument. The
loss must meet the conditions of :doc:`Background <background>`.

.. code-block:: python

   class Cauchy(qmm.Loss):
       """The loss `φ(u) = log(1 + u²) / 2`."""

       def __init__(self):
           super().__init__(inf=1, convex=False, coercive=True)

       def value(self, point):
           return np.log(1 + point ** 2) / 2

       def gradient(self, point):
           return point / (1 + point ** 2)

   prior = qmm.Objective(V, Vt, Cauchy(), hyper=0.01)

Contribute
----------

Feel free to `contribute <https://github.com/forieux/qmm/>`_ with issues or pull
request.
