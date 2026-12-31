Installation and quick start
============================

Installation
------------

Python 3.11 or 3.12 is recommended: these are the versions tested.

.. code-block:: bash

   git clone https://github.com/ArcetriAdaptiveOptics/Semi-analytic-Error-Budget.git
   cd Semi-analytic-Error-Budget
   pip install -e .

Quick start
-----------

From the repository root:

.. code-block:: bash

   python scripts/main_saeb.py params_SOUL.yaml

This prints the RMS of each error term and shows the summary plots. To change the
system, copy a ``params_*.yaml`` file, edit it and pass its name instead.

From Python:

.. code-block:: python

   from scripts.main_saeb import run

   result = run("params_SOUL.yaml", return_std=True)
   print(result["std_total"])   # total residual, nm RMS

Building this documentation
---------------------------

.. code-block:: bash

   pip install -r docs/requirements.txt
   cd docs
   make html

The result is in ``docs/_build/html/index.html``.
