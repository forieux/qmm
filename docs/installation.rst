Installation
============

Q-MM only depends on ``numpy`` and requires Python 3.9 or later. Install it with
``pip``

.. code-block:: sh

   pip install qmm

or add it to a project with `uv <https://docs.astral.sh/uv/>`_ or `poetry
<https://python-poetry.org/>`_

.. code-block:: sh

   uv add qmm
   poetry add qmm

Finally, since the toolbox is essentially just one file, and if ``numpy`` is
installed, you can also copy the ``qmm`` directory from a `GitHub release
<https://github.com/forieux/qmm/releases>`_ (or from a clone) where your code can
find it, or copy only the ``qmm.py`` file. In both cases, do

.. code-block:: python

   import qmm
