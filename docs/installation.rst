Installation
============

Q-MM only depends on ``numpy`` and requires Python 3.12 or later. Install it with
``pip``

.. code-block:: sh

   pip install qmm

or add it to a project with `uv <https://docs.astral.sh/uv/>`_ or `poetry
<https://python-poetry.org/>`_

.. code-block:: sh

   uv add qmm
   poetry add qmm

Finally, if ``numpy`` is installed, you can also copy the ``qmm`` directory from a
`GitHub release <https://github.com/forieux/qmm/releases>`_ (or from a clone)
where your code can find it. In all cases, do

.. code-block:: python

   import qmm
