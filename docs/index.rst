======================
 Q-MM's documentation
======================

Q-MM is a small Python toolbox to optimize differentiable objective functions

.. math::

   \hat x = \underset{x}{\text{arg min}}\ J(x)

by Majorization-Minimization with quadratic surrogate functions. In particular,
**no line search** is necessary and the step has a **closed-form formula**, with
guaranteed convergence and without sub-iteration. The explicit step formula
allows fast convergence of the algorithm to a minimizer with few tuning
parameters. However, the objective function must meet conditions, see
:doc:`Background <background>`.

Features
========

- The ``mmmg`` (or 3MG), Majorize-Minimize Memory Gradient algorithm.
- The ``mmcg``, Majorize-Minimize Conjugate Gradient algorithm.
- The ``lcg`` and ``pcg``, Linear Conjugate Gradient algorithms for quadratic
  objectives.
- *No line search*: the step is obtained from a closed-form formula.
- *No conjugacy choice*: a conjugacy strategy is not necessary thanks to the
  subspace nature of the algorithms. The ``mmcg`` algorithm uses a Polak-Ribière
  formula.
- Generic and flexible: there is no restriction on the number of regularizers or
  their type, nor on the data terms.
- Base classes for objectives and losses make new ones easy to implement.
- Just one file if you like quick and dirty installation, but available with
  ``pip``.
- Comes with examples of linear operators.

Contribute
==========

The code is hosted on `Github <https://github.com/forieux/qmm/>`_ under GPLv3
License. Feel free to contribute or submit `issue
<https://github.com/forieux/qmm/issues>`_.

Author
======

If you are having issues, please let us know

orieux AT l2s.centralesupelec.fr

`F. Orieux <https://pro.orieux.fr>`_ and R. Abirizk are affiliated to the Signal
and Systems Laboratory `L2S <https://l2s.centralesupelec.fr/>`_.

Acknowledgement
===============

The authors would like to thank Jérôme Idier, `Saïd Moussaoui
<https://scholar.google.fr/citations?user=Vkr8yxkAAAAJ&hl=fr>`_ and `Émilie
Chouzenoux <http://www-syscom.univ-mlv.fr/~chouzeno/>`_. É. Chouzenoux also has
a Matlab package that implements 3MG for image deconvolution on her `webpage
<http://www-syscom.univ-mlv.fr/~chouzeno/Logiciel.html>`_.

License
=======

The project is licensed under the GPLv3 license and has a DOI with Zenodo. If
you use the library, please cite it (you can change the version number).

::

    @software{francois_orieux_2022_6373070,
      author       = {François Orieux and Ralph Abirizk},
      title        = {Q-MM: The Quadratic Majorize-Minimize Python toolbox},
      month        = mar,
      year         = 2022,
      publisher    = {Zenodo},
      version      = {0.12.0},
      doi          = {10.5281/zenodo.6373069},
      url          = {https://doi.org/10.5281/zenodo.6373069}
    }

and associated publications, see :doc:`Background <background>`.

.. toctree::
   :maxdepth: 2
   :caption: Table of contents
   :hidden:

   background
   installation
   tutorial
   qmm
   operators
   extend
