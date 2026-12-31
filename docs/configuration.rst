.. _configuration-configuration-files:

Configuration files
===================

Every run is described by one YAML file (``params_*.yaml``). This page lists each
key, its unit, and the scripts that use it.

.. contents:: On this page
   :local:
   :depth: 2

.. _configuration-which-file-is-read-by-which-script:

Which file is read by which script
----------------------------------

.. list-table::
   :header-rows: 1
   :widths: 54 60

   * - Script
     - YAML file
   * - ``scripts/main_saeb.py``
     - Given on the command line. ``params_mod4_polynomial.yaml`` and ``params_mod3_bin2.yaml`` are for the controller optimization and do not run here, see :ref:`Known inconsistencies <configuration-known-inconsistencies>`
   * - ``Total_Variance.py``
     - ``params_SOUL.yaml`` or ``params_ANDES.yaml``, chosen by the variable ``system`` at the top of the script
   * - ``Total_variance_SOUL.py``
     - ``params_Total_variance_SOUL.yaml``
   * - ``Total_Variance_FACS.py``
     - ``params_ANDES_FACS.yaml``
   * - ``SOUL_LUCI2.py``
     - ``params_Total_variance_SOUL_LUCI2.yaml``, used as a template (see below)
   * - ``examples/optimization_leaky_multimode_multiseeing.py``
     - ``params_mod3_bin2.yaml``

``SOUL_LUCI2.py`` runs ``main_saeb`` once per observation. For each one it overwrites
``atmosphere.seeing``, ``guide_star.magn``, ``control.bin``, ``control.sampling_time`` and
``plant.total_delay`` (1 frame if the sampling time is at least 1.67 ms, otherwise 2).
Values of these keys in the template are therefore ignored. Depending on the options
at the top of the script, it can also change ``n_modes`` in ``binning_configs``.

.. _configuration-general-rules:

General rules
-------------

- **Paths** in ``data`` are relative to the directory you run from. Run the scripts
  from the repository root.
- **Exponential notation:** write ``2.0e-3`` or ``0.002``, not ``2e-3``. PyYAML reads a
  number in exponential notation as a float only if it has both a decimal point and a signed exponent;
  ``2e-3`` and ``6e9`` are loaded as text. ``flux_photons: 6e9`` works because the code
  converts that key explicitly; most other keys are not converted.
- **Mode numbering** starts at 0: modes 0 and 1 are tip and tilt.
- **Fixed in the code**, not in the YAML: a single turbulence layer at the ground,
  an on-axis source, the fitting coefficient (0.2778) and the aliasing PSD slope (-17/3).

.. _configuration-sections:

Sections
--------

"Total_Variance scripts" below means ``Total_Variance.py`` and ``Total_variance_SOUL.py``.

.. _configuration-telescope:

``telescope``
~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 16 8 51

   * - Key
     - Unit
     - Meaning
   * - ``telescope_diam``
     - m
     - Pupil diameter. No central obstruction is modelled.

.. _configuration-atmosphere:

``atmosphere``
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 13 8 60

   * - Key
     - Unit
     - Meaning
   * - ``seeing``
     - arcsec
     - Seeing at 500 nm **along the line of sight**: there is no zenith angle key, so include the airmass in this value. Converted to r0 = 0.9759 λ / seeing.
   * - ``outer_scale``
     - m
     - von Kármán outer scale L0.
   * - ``wind_speed``
     - m/s
     - Speed of the single layer. Sets the turbulence PSD and the knee frequency of the aliasing PSD.

.. _configuration-wavefront_sensor:

``wavefront_sensor``
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 14 60

   * - Key
     - Unit
     - Meaning
   * - ``number_of_sub``
     - \-
     - Sub-apertures across the diameter. Sets the photons per sub-aperture.
   * - ``modulation_radius``
     - λ/D
     - Modulation radius of the run. Optical gains and aliasing slopes are interpolated at this value.
   * - ``value_for_F_excess_noise``
     - \-
     - Excess noise factor F as a standard deviation (1.414 for an EMCCD). The code uses F².
   * - ``sky_backgr``
     - e-/pixel/frame
     - Sky background.
   * - ``dark_curr``
     - e-/pixel/frame
     - Dark current, **per frame** and not per second.
   * - ``noise_readout``
     - e- RMS/pixel
     - Read-out noise.

``sky_backgr`` and ``dark_curr`` do not scale with the sampling time or binning: update
them by hand when you change either.

.. _configuration-guide_star:

``guide_star``
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 14 8 59

   * - Key
     - Unit
     - Meaning
   * - ``flux_photons``
     - ph/s/m²
     - Flux of a **magnitude 0** star, including total throughput.
   * - ``magn``
     - mag
     - Guide star magnitude.

The photons per pixel per frame are

.. math::

   n_{pix} = \frac{1}{4}\, F_0\, T\, \left(\frac{D}{N_{sub}}\right)^2 10^{-m/2.5}

with :math:`F_0` = ``flux_photons``, :math:`T` = ``sampling_time``, :math:`D` = ``telescope_diam``,
:math:`N_{sub}` = ``number_of_sub`` and :math:`m` = ``magn``. The factor 1/4 is the four pyramid
pixels of each sub-aperture. ``flux_photons`` is **per square metre**: do not multiply
it by the collecting area.

.. _configuration-data:

``data``
~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 23 60

   * - Key
     - Content
   * - ``reconstruction_matrix``
     - Reconstruction matrix R (2D), or directly the vector of noise propagation coefficients diag(R Rᵀ) (1D). Needs at least ``n_modes`` coefficients. Its number of modes is the number of **reconstructed** modes, which sets the knee of the aliasing PSD.
   * - ``sigma_slopes``
     - RMS of the aliasing slopes versus modulation radius and seeing.
   * - ``optical_gain_models``
     - Two files, ``[low, high]``: modal optical gains versus seeing at two modulation radii.
   * - ``optical_gain_cube``
     - Alternative to the above, SOUL only: optical gains versus mode, binning and magnitude.
   * - ``windshake_psd``
     - Tip/tilt PSD of wind shake and vibrations.
   * - ``modal_psd_alias``
     - Simulated modal aliasing PSD. Used only for a comparison plot in ``Total_Variance.py`` with ``system = "ANDES"``; it never enters the error budget.

- **Optical gains:** give either ``optical_gain_models`` or ``optical_gain_cube``. If both
  are present, the Total_Variance scripts stop with an error, while ``main_saeb.py``
  uses ``optical_gain_models`` without warning. To use the cube with a ``binning_configs``
  table, remove ``optical_gain_models`` from the table entries too.
- **File names matter:** the scripts read the modulation
  radius from the ``modN`` part of the optical gain file name (``..._mod3.fits`` means
  3 λ/D). Keep it when you add files.
- **Extrapolation:** seeing and modulation radius outside the tabulated range are
  linearly extrapolated without warning.
- **No wind shake:** in ``main_saeb.py``, remove ``windshake_psd`` or set it to ``""``. The
  other scripts need a file; ``Total_variance_SOUL.py`` can switch it off with
  ``display.enable_PSD_vibr: false``.

.. _configuration-plant:

``plant``
~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 26 8 60

   * - Key
     - Unit
     - Meaning
   * - ``numerator``, ``denominator``
     - \-
     - Coefficients of the plant transfer function in z, highest power first. ``[1]`` and ``[1]`` mean no dynamics other than the delay.
   * - ``total_delay``
     - frames
     - Total loop delay (WFS + RTC + DM), an integer. Gain sweeps accept only 1 to 4.

.. _configuration-frequency_ranges:

``frequency_ranges``
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 9 57

   * - Key
     - Unit
     - Meaning
   * - ``temporal_freqs_min``
     - log10(Hz)
     - **Exponent** of the lowest frequency: ``-3`` means 10⁻³ Hz.
   * - ``temporal_freqs_n``
     - \-
     - Number of logarithmically spaced frequencies.

The highest frequency is always Nyquist, 1/(2 ``sampling_time``).

.. _configuration-control:

``control``
~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 8 60

   * - Key
     - Unit
     - Meaning
   * - ``n_modes``
     - \-
     - Number of corrected modes, including tip and tilt. It can be lower than the number of reconstructed modes.
   * - ``sampling_time``
     - s
     - Loop sampling time.
   * - ``slope_computer_weights``
     - \-
     - Weights of the four pyramid pixels in the noise formula: ``[1, 1, 1, 1]`` for classical slopes, ``[1, 0, 0, 0]`` for intensity-based slopes.
   * - ``bin``
     - \-
     - Detector binning. Selects the entry of ``binning_configs`` or the binning in ``optical_gain_cube``. Always required by the Total_Variance scripts. Alone it does **not** change the photons per pixel.
   * - ``gain_*``
     - \-
     - See the next section.

.. _configuration-display:

``display``
~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 23 8 55 60

   * - Key
     - Default
     - Used by
     - Meaning
   * - ``enabled``
     - ``true``
     - ``main_saeb.py``, Total_Variance scripts (required there)
     - Show the plots.
   * - ``summary_modes_to_plot``
     - ``null``
     - ``main_saeb.py``
     - List of modes in the summary plot; ``null`` selects them automatically.
   * - ``wavelength_nm``
     - 2200
     - ``main_saeb.py``
     - Wavelength (nm) of the Strehl ratio estimate.
   * - ``enable_PSD_vibr``
     - required
     - ``Total_variance_SOUL.py``
     - ``false`` sets the wind shake PSD to zero.

.. _configuration-choosing-the-loop-gain:

Choosing the loop gain
----------------------

These rules apply to an integrator controller. ``control.gain_mode`` selects the policy:

.. list-table::
   :header-rows: 1
   :widths: 20 60 60

   * - ``gain_mode``
     - Behaviour
     - Available in
   * - ``block_optimization``
     - One gain per block of modes, chosen to minimize the residual variance. **Recommended.**
     - All main scripts; the only one accepted by ``Total_Variance_FACS.py``
   * - ``fixed``
     - Gains given in the YAML
     - ``main_saeb.py``, Total_Variance scripts
   * - ``legacy_sweep``
     - Older sweep with separate tip/tilt and higher-order gains
     - Total_Variance scripts

If ``gain_mode`` is missing it is inferred: ``gain_block_sizes`` gives
``block_optimization``, ``gain_value`` or ``gain_vector`` gives ``fixed``. With only ``gain_n``, a
single number above 1 gives ``legacy_sweep``, anything else ``fixed``. Setting it explicitly
is clearer.

``legacy_sweep`` optimizes the gains only with ``gain_n: 1``. With ``gain_n`` equal to
``n_modes`` it applies a linear ramp of gains across the modes, without optimization.

.. _configuration-block_optimization:

``block_optimization``
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: yaml

   gain_mode: block_optimization
   gain_min: 0.01
   gain_max_margin: 0.8          # optional, default 0.8
   gain_block_sizes: [2, null]   # tip/tilt, then all the remaining modes

- ``gain_block_sizes``: number of modes in each block. The sizes must add up to
  ``n_modes``; a final ``null`` takes all the remaining modes.
- ``gain_max_margin``: the sweep goes from ``gain_min`` up to this fraction of the
  integrator stability limit. The default 0.8 keeps a gain margin of at least 1.9 dB.
- The grid step is fixed at 0.05, starting from ``gain_min``, so the optimum is quantized
  and the last gain can be up to 0.05 below the limit.
- Do not set ``gain_value`` or ``gain_vector`` as well: ``main_saeb.py`` stops with an error,
  the other scripts may ignore them silently.

.. list-table::
   :header-rows: 1
   :widths: 22 8 8 8 8

   * - ``total_delay`` (frames)
     - 1
     - 2
     - 3
     - 4
   * - Stability limit
     - 2.0
     - 1.0
     - 0.618
     - 0.445

The limits assume a plant that is a pure delay. They are not recomputed if you change
``plant.numerator`` or ``plant.denominator``.

.. _configuration-fixed:

``fixed``
~~~~~~~~~

.. code-block:: yaml

   gain_mode: fixed
   gain_value: [0.5, 0.3]
   gain_n:     [2, 3998]         # modes using each gain, must add up to n_modes

``main_saeb.py`` also accepts three shorter forms: a single number in ``gain_value``; a
``gain_vector`` with one gain per mode; or ``gain_n: 1`` with ``gain_min``, which applies
``gain_min`` to all modes.

The Total_Variance scripts accept only the list form, and also in this mode they require
``gain_min`` (not used) and a ``total_delay`` between 1 and 4.

.. _configuration-detector-binning-binning_configs:

Detector binning: ``binning_configs``
-------------------------------------

This optional table lets you change binning by editing only ``control.bin``. The entry
whose key matches ``control.bin`` overwrites the values in the other sections:

.. list-table::
   :header-rows: 1
   :widths: 60 32

   * - Key in the entry
     - Overwrites
   * - ``n_modes``
     - ``control.n_modes``
   * - ``n_subapert``
     - ``wavefront_sensor.number_of_sub``
   * - ``reconstruction_matrix``, ``sigma_slopes``, ``modal_psd_alias``, ``optical_gain_models``, ``optical_gain_cube``
     - The same key in ``data``

- When the table is present, **editing** ``control.n_modes`` **has no effect** if the entry
  defines ``n_modes``. Edit the entry instead.
- ``sampling_time``, ``total_delay``, noise and background are not part of the table.
- The run stops if ``control.bin`` has no matching entry.

If an entry has fewer ``n_modes`` than its optical gain files, ``main_saeb.py`` lowers the
optical gains to account for the larger residual, using the tables of the other
binnings. The Total_Variance scripts do not apply this correction.

.. _configuration-controller-optimization-optimization:

Controller optimization: ``optimization``
-----------------------------------------

Read by ``src/initialization_utils.py``, used by the leaky integrator example. The
section is
required there and ignored by the main scripts. The example works only with
``ctrl_type: 3``; the other types are accepted by the library but no script uses them.

.. list-table::
   :header-rows: 1
   :widths: 11 60

   * - Key
     - Meaning
   * - ``ctrl_type``
     - ``1`` integrator, ``2`` generic polynomial (IIR) controller, ``3`` leaky integrator
   * - ``order``
     - ``[numerator, denominator]`` polynomial orders. Required for ``ctrl_type: 2``.

For types 1 and 3, the starting gain is the first element of ``control.gain_value``, or
``control.gain_min`` if absent; ``gain_min`` is always required and the upper bound is 1.
For type 3, ``control.forgetting_factor`` sets the starting forgetting factor (default
0.8, bounds 0.7 to 1).

.. _configuration-facs-tiptilt-sensor:

FACS tip/tilt sensor
--------------------

Read only by ``Total_Variance_FACS.py``. The method is described in
:doc:`facs`.
In this script ``control.n_modes`` still includes tip and tilt, so the pyramid corrects
``n_modes`` - 2 modes.

``wavefront_sensor_facs``

.. list-table::
   :header-rows: 1
   :widths: 60 21 60

   * - Key
     - Unit
     - Meaning
   * - ``value_for_F_excess_noise``, ``sky_backgr``, ``dark_curr``, ``noise_readout``
     - as ``wavefront_sensor``
     - FACS detector.
   * - ``wavelength``
     - nm
     - Sensing wavelength.
   * - ``flux_mode``
     - \-
     - ``shared`` (default): same band, split by a beamsplitter. ``independent``: separate band, photometry from ``guide_star_facs``.
   * - ``flux_split``
     - \-
     - Fraction of the flux sent to FACS, between 0 and 1 excluded. The pyramid keeps the rest. Only for ``shared``.
   * - ``n_pixels``
     - pixel
     - Side of the window around the spot.
   * - ``n_samp``
     - pixel per λ/D
     - Detector sampling, an integer of at least 2 (2 is Nyquist).
   * - ``fwhm_weight_pix``
     - pixel
     - FWHM of the Gaussian centroid weight.
   * - ``threshold``, ``order``, ``npoints``
     - \-
     - Passed to MASTSEL ``meanVarPixelThr``. ``-.inf`` means no threshold.

``guide_star_facs``: ``flux_photons`` and ``magn``, defined as in ``guide_star``. Required
only for ``flux_mode: independent``.

``control_facs`` (optional)

.. list-table::
   :header-rows: 1
   :widths: 29 60

   * - Key
     - Default
   * - ``sampling_time``
     - ``control.sampling_time``
   * - ``total_delay``, in FACS frames
     - ``plant.total_delay``. Required if the FACS sampling time differs from the pyramid's.
   * - ``gain_max_margin``
     - ``control.gain_max_margin``

The FACS gain cannot be set: it is always chosen by a sweep.

.. _configuration-keys-that-have-no-effect:

Keys that have no effect
------------------------

These appear in some files but do not change any result: ``telescope.collect_area``,
``system.name``, ``display.show_legacy_plots``, ``wavefront_sensor.modal_radius_andes`` and
``wavefront_sensor.modal_radius_soul``.

.. _configuration-known-inconsistencies:

Known inconsistencies
---------------------

Open issues found while writing this page. Remove each entry when it is fixed.

**They change the results**

- **Aliasing PSD with a single wind speed.** The SOUL files were simulated with four
  layers (2, 4, 6 and 25 m/s), but the budget uses one. The fast layer moves aliasing to
  higher frequencies, so at low loop frequency and low gain the aliasing residual is
  underestimated (up to a factor of about 2 in RMS for bin 1 at 200 Hz with gain 0.1). See
  :ref:`theory-aliasing-error`.
- **Aliasing overestimated**, probably because the model treats the aliasing slopes as
  uncorrelated. For ANDES binning 1 (seeing 0.8", modulation 3 λ/D) the simulated modal variance is 0.4
  times the modelled one, so the RMS is overestimated by a factor of about 1.6
  (``examples/verify_aliasing_energy.py``). For SOUL the variance ratio is between 0.74 and
  0.96, assuming the same seeing and modulation.
- **Seeing axes of the ANDES files.** The aliasing slopes of all binnings use the seeing
  at zenith, the optical gains of binnings 2 and 4 the seeing along the line of sight,
  1.09 times larger. The code uses ``atmosphere.seeing``, which is along the line of sight,
  for both. At 0.8" and modulation 3 λ/D the RMS of the input aliasing is about 3% too high
  for binning 2 and 2% too low for binning 4.

**They stop the run or mislead**

- **Configurations not meant for** ``main_saeb.py``. ``params_mod4_polynomial.yaml`` has no
  ``gain_min`` and ``params_mod3_bin2.yaml`` has a list ``gain_n`` without ``gain_value``, so
  ``main_saeb.py`` stops with an error. They are for the controller optimization
  (``ctrl_type`` 2 and 3), which ``main_saeb.py`` does not support.
- **Missing data file.** The ``reconstruction_matrix`` of ``params_mod3_bin2.yaml`` is not in
  the repository, so ``examples/optimization_leaky_multimode_multiseeing.py`` does not run.
- ``speculaconfig/main_soul_data_generator.py`` calls ``calib_corrvec.yml`` and
  ``calib_simpc_nofit.yml``, which are not in the repository, and reads ``pyr_pc_modes.fits``,
  which no configuration writes.
