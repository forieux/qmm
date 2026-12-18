Installation
============

Q-MM only depends on ``numpy`` and `array-api-compat
<https://data-apis.org/array-api-compat/>`_, and requires Python 3.12 or later.
Install it with ``pip``

.. code-block:: sh

   pip install qmm

or add it to a project with `uv <https://docs.astral.sh/uv/>`_ or `poetry
<https://python-poetry.org/>`_

.. code-block:: sh

   uv add qmm
   poetry add qmm

PyTorch, JAX or CuPy are not needed but the library is compatible with them, see
:ref:`other-libraries`.

Finally, if the two dependencies are installed, you can also copy the ``qmm``
directory from a `GitHub release <https://github.com/forieux/qmm/releases>`_ (or
from a clone) where your code can find it. In all cases, do

.. code-block:: python

   import qmm
