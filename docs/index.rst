Semi-analytic Error Budget
==========================

Error budget of single-conjugate adaptive optics systems with a pyramid wavefront
sensor. Given a telescope, atmosphere, sensor and control loop, it estimates the
residual wavefront error and its breakdown into fitting, temporal, aliasing and
measurement noise errors.

It follows `Agapito & Pinna 2019 <https://doi.org/10.1117/1.JATIS.5.4.049001>`__.
Optical gains, noise propagation and aliasing slopes come from end-to-end simulations;
the rest is analytic, so a run takes seconds to minutes. Configurations for SOUL (LBT)
and ANDES (ELT) are included.

Before using the results, check the
:ref:`known inconsistencies <configuration-known-inconsistencies>`.

User guide
----------

.. toctree::
   :maxdepth: 2

   installation
   scripts
   configuration
   theory
   data_files
   facs

Reference
---------

.. toctree::
   :maxdepth: 2

   api

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
