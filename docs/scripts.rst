.. _scripts-scripts-which-one-to-run:

Scripts: which one to run
=========================

Run everything **from the repository root**, because data paths in the YAML files are
relative to it. If Python cannot find the ``src`` package, install the repository once
with ``pip install -e .``.

.. list-table::
   :header-rows: 1
   :widths: 58 60

   * - I want to...
     - Run
   * - Compute the budget of one configuration
     - :ref:`scripts/main_saeb.py <scripts-scriptsmain_saebpy>`
   * - Get more diagnostic plots for ANDES or SOUL
     - :ref:`Total_Variance.py <scripts-total_variancepy-and-total_variance_soulpy>`
   * - Compute the SOUL budget with a switch for vibrations
     - :ref:`Total_variance_SOUL.py <scripts-total_variancepy-and-total_variance_soulpy>`
   * - Use a full-aperture sensor for tip/tilt
     - :ref:`Total_Variance_FACS.py <scripts-total_variance_facspy>`
   * - Compare the budget with LUCI observations
     - :ref:`SOUL_LUCI2.py <scripts-soul_luci2py>`
   * - Look at PSDs or optical gains, optimize a leaky integrator
     - :ref:`examples/ <scripts-examples>`

If in doubt use ``main_saeb.py``: it takes the YAML file as an argument.

To run without opening windows, put ``MPLBACKEND=Agg`` before the command:

.. code-block:: bash

   MPLBACKEND=Agg python scripts/main_saeb.py params_SOUL.yaml

.. _scripts-scriptsmain_saebpy:

``scripts/main_saeb.py``
------------------------

.. code-block:: bash

   python scripts/main_saeb.py params_SOUL.yaml

- **Input:** a YAML file. A relative path is searched from the repository root.
- **Prints:** variance (nm²) and RMS (nm) of each term and of the total. Wind shake is
  listed separately from the temporal error of the turbulence. This summary is
  printed only if ``display.enabled`` is true.
- **Plots:** a summary figure and, with ``block_optimization``, the gain sweep.
- **Saves:** nothing.
- **Time:** about 25 s for SOUL with 630 modes on a 10-core laptop.

It can also be called from Python, which returns all the results:

.. code-block:: python

   from scripts.main_saeb import run

   result = run("params_SOUL.yaml", return_std=True)
   print(result["std_total"], result["sr_estimation"])

.. list-table::
   :header-rows: 1
   :widths: 60 57

   * - Key
     - Content
   * - ``std_fit``, ``std_temp``, ``std_vibr``, ``std_alias``, ``std_meas``, ``std_total``
     - RMS in nm
   * - ``std_tt``
     - RMS in nm of modes 0 and 1, all terms except fitting
   * - ``sr_estimation``
     - Strehl ratio at ``display.wavelength_nm`` (default 2200 nm)

With ``return_std=False``, the default, the keys start with ``var_`` and are in nm². The
command line option ``--return-std`` only changes this returned dictionary, so it has no
visible effect from a terminal.

.. _scripts-total_variancepy-and-total_variance_soulpy:

``Total_Variance.py`` and ``Total_variance_SOUL.py``
----------------------------------------------------

.. code-block:: bash

   python Total_Variance.py
   python Total_variance_SOUL.py

- **Input:** a fixed YAML file for each script. In ``Total_Variance.py``, choose it with
  ``system = "SOUL"`` or ``system = "ANDES"`` at the top of the script.
- **Prints:** RMS (nm) of each term, in open and closed loop. Here the temporal error
  **includes** wind shake, unlike in ``main_saeb.py``.
- **Plots:** both show variance versus mode and the gain sweep. ``Total_Variance.py`` also
  shows transfer functions, PSDs and a comparison of optical gains.
- **Saves:** nothing.

.. _scripts-total_variance_facspy:

``Total_Variance_FACS.py``
--------------------------

.. code-block:: bash

   python Total_Variance_FACS.py

- **Input:** ``params_ANDES_FACS.yaml``.
- **Prints:** RMS (nm) of the pyramid terms (tip/tilt excluded), of the FACS tip/tilt
  terms and of the total, then the FACS loop and spot parameters.
- **Plots and saves:** nothing.

If the output says that the best FACS gain is at the top of the sweep, the gain is
limited by ``gain_max_margin`` and not by the noise.

.. _scripts-soul_luci2py:

``SOUL_LUCI2.py``
-----------------

.. code-block:: bash

   python SOUL_LUCI2.py

Runs ``main_saeb`` for the LUCI observations in ``data/LBT/Table_CAT_LUCI_DX_SKY.sav`` and
compares the results with the measured Strehl ratio and tip/tilt residual.

.. warning::

   Each run overwrites the files in ``results/LBT/``, which are tracked by git.

The results in the repository were computed with the old vibration file
(``LBTelabVibrations_2019``), not with the one now set in the template, so a new run gives
different values.

The options are variables at the top of the script:

.. list-table::
   :header-rows: 1
   :widths: 23 60

   * - Variable
     - Meaning
   * - ``analysis_mode``
     - ``"all"``: one run for each group of observations with the same star, binning and frame rate, using the median seeing and magnitude. ``"single"``: only the observation ``tn_target``, set further down in the script.
   * - ``use_ao_seeing``
     - ``True`` uses the seeing estimated from AO data, ``False`` the DIMM seeing.
   * - ``force_bin1``
     - Runs all the cases with binning 1.
   * - ``force_bin1_keep_modes``
     - With ``force_bin1``, corrects the number of modes of the original binning instead of 630.

- **Input:** the ``.sav`` table and ``params_Total_variance_SOUL_LUCI2.yaml`` as a template
  (:ref:`which keys are overwritten <configuration-which-file-is-read-by-which-script>`).
- **Saves** in ``results/LBT/``: ``SAEB_results_all_groups.csv`` and ``.fits``,
  ``SR_LUCI_vs_SR_ESTIMATION_by_binning.png`` and
  ``TT_residual_comparison_by_binning.png``; or ``SAEB_results_single_TN.csv`` and ``.fits``
  in ``"single"`` mode. The last YAML file used is left in ``tmp/LBT/``.
- **Two Strehl estimates:** ``SR_SAEB`` is at the wavelength of the observation
  (``LAMBDA_LUCI``), ``SR_ESTIMATION`` at ``display.wavelength_nm``. Use ``SR_SAEB`` to
  compare with the measured ``SR_LUCI``, as the plot does (despite its file name). A value
  of -1 in the input columns means "not available".

.. _scripts-examples:

Examples
--------

.. list-table::
   :header-rows: 1
   :widths: 54 60 23

   * - Script
     - What it does
     - Input
   * - ``examples/plot_psds.py``
     - Input and output PSDs of one mode. PSDs are in nm²/Hz. Mode, gain and number of modes are arguments of ``plot_system_psds``, set at the end of the file.
     - ``params_SOUL.yaml``
   * - ``examples/plot_optical_gains.py``
     - Optical gains versus mode and versus seeing
     - ``params_ANDES.yaml``
   * - ``examples/verify_aliasing_energy.py``
     - Compares the aliasing variance from the slopes, from the analytic PSD and from the simulated PSD
     - ``params_ANDES.yaml``
   * - ``examples/optimization_leaky_multimode_multiseeing.py``
     - Optimizes gain and forgetting factor of a leaky integrator for several modes, seeing values and magnitudes. Saves figures in ``figures/`` and Excel tables in ``tables/``.
     - ``params_mod3_bin2.yaml``
   * - ``examples/plot_optical_gains_leaky.py``
     - Optical gains for several modulation radii, with figures and Excel tables, saved in ``optical_gain/``
     - ``params_mod3_bin2.yaml``

``optimization_leaky_multimode_multiseeing.py`` **does not run as it is**, because an input
file is missing. See
:ref:`Known inconsistencies <configuration-known-inconsistencies>`.

.. _scripts-tests:

Tests
-----

.. code-block:: bash

   pip install pytest
   pytest

The suite takes less than a minute. The same tests run on GitHub for every pull
request, on Linux, macOS and Windows.

.. _scripts-generating-the-input-data:

Generating the input data
-------------------------

``speculaconfig/`` contains reference SPECULA configurations for the SOUL calibrations. They
are incomplete and are not required to compute a budget, see
:ref:`data_files-how-the-files-are-generated`.
