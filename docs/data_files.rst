.. _data_files-data-files:

Data files
==========

The FITS files in ``src/file_fits/`` hold the quantities that the budget takes from
end-to-end simulations or measurements. This page describes their format, lists the
files in the repository and explains how to add a new system.

The YAML keys that point to them are in :ref:`configuration-data`; how
they enter the equations is in :doc:`theory`.

.. _data_files-formats:

Formats
-------

Shapes are given in NumPy order. "HDU 0" is the primary HDU.

.. _data_files-noise-propagation-coefficients-reconstruction_matrix:

Noise propagation coefficients: ``reconstruction_matrix``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 24 39

   * - HDU
     - Shape
     - Content
   * - 1 if present, otherwise 0
     - ``(n_modes,)``
     - :math:`p_i = (R R^T)_{ii}`
   * -
     - or ``(n_modes, n_slopes)``
     - The matrix :math:`R`: the code computes :math:`p_i`

Units are nm² of wavefront per unit of slope variance. The slopes must follow the
convention set by :ref:`slope_computer_weights <theory-measurement-noise>`.

All the files in the repository contain the vector, not the matrix.

.. _data_files-optical-gains-optical_gain_models:

Optical gains: ``optical_gain_models``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One file for each modulation radius.

.. list-table::
   :header-rows: 1
   :widths: 8 21 25

   * - HDU
     - Shape
     - Content
   * - 0
     - ``(n_seeing, n_modes)``
     - Optical gain, not squared
   * - 1
     - ``(n_seeing,)``
     - Seeing in arcsec

- The two files of a pair must have the same seeing axis.
- ``n_modes`` must be at least the number of corrected modes.
- The name must contain the modulation radius as ``modN``, e.g. ``SOUL_og_mod3_bn2.fits``.

.. _data_files-optical-gains-optical_gain_cube-soul-only:

Optical gains: ``optical_gain_cube`` (SOUL only)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 8 12 39

   * - HDU
     - Shape
     - Content
   * - 0
     - \-
     - Empty
   * - 1
     - ``(11,)``
     - Magnitudes, 7.5 to 17.5
   * - 2
     - ``(4,)``
     - Binning, 1 to 4
   * - 3
     - ``(6,)``
     - Mode indices: 0, 4, 7, 50, 100, 300
   * - 4
     - ``(6, 4, 11)``
     - Optical gain (mode, binning, magnitude)

The cube contains zeros where a mode was not corrected. The code interpolates linearly
towards them, so the gains beyond the last non-zero mode are too low, and the run stops
only where a gain is exactly 0. Stay within these limits:

.. list-table::
   :header-rows: 1
   :widths: 8 9 10

   * - Binning
     - Modes
     - Magnitude
   * - 1
     - up to 301
     - up to 13.5
   * - 2
     - up to 101
     - up to 15.5
   * - 3, 4
     - up to 51
     - up to 16.5

.. _data_files-aliasing-slopes-sigma_slopes:

Aliasing slopes: ``sigma_slopes``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 8 22 60

   * - HDU
     - Shape
     - Content
   * - 0
     - ``(2, n_mod, n_seeing)``
     - ``[0]``: seeing in arcsec, repeated for each modulation; ``[1]``: RMS of the aliasing slopes
   * - 1
     - ``(n_mod,)``
     - Modulation radius in λ/D, in any order

HDU 1 is mandatory. Any further plane in HDU 0 is ignored.

.. _data_files-wind-shake-and-vibrations-windshake_psd:

Wind shake and vibrations: ``windshake_psd``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 8 23 60

   * - HDU
     - Shape
     - Content
   * - 0
     - ``(1 + n_modes, n_freq)``
     - ``[0]``: frequency in Hz; ``[1]``, ``[2]``: PSD of tip and tilt in nm²/Hz

The code converts it to rad/s, interpolates it on the frequencies of the run, sets it to
zero outside its range and rescales it to keep the original variance.

.. _data_files-modal-aliasing-psd-modal_psd_alias:

Modal aliasing PSD: ``modal_psd_alias``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 8 23 60

   * - HDU
     - Shape
     - Content
   * - 0
     - ``(n_freq, 1 + n_modes)``
     - Column 0: frequency in Hz; other columns: PSD of each mode in nm²/Hz, without optical gain

Note that frequency is on the **rows** here, unlike in the wind shake file. It is used
only for a comparison plot.

.. _data_files-files-in-the-repository:

Files in the repository
-----------------------

Names follow this scheme, for example
``SOUL_pyr40x40_wl750_fv2.1_ma3_bn1_mn630_noise_prop_coeff.fits``:

.. list-table::
   :header-rows: 1
   :widths: 13 33

   * - Part
     - Meaning
   * - ``pyr40x40``
     - Sub-apertures
   * - ``wl750``
     - Sensing wavelength in nm
   * - ``fv2.1``
     - Field of view in arcsec
   * - ``ma3``, ``mod3``
     - Modulation radius in λ/D
   * - ``bn1``, ``b1``
     - Detector binning
   * - ``mn630``
     - Number of modes
   * - ``slInten``
     - Slopes are normalized intensities

.. _data_files-soul-in-srcfile_fitslbt:

SOUL, in ``src/file_fits/LBT/``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 8 8 8 29 44 33

   * - Binning
     - Sub-aps
     - Modes
     - Propagation coefficients
     - Optical gains
     - Aliasing slopes
   * - 1
     - 40
     - 630
     - ``SOUL_pyr40x40_..._mn630_...``
     - ``SOUL_og_mod0_ext630``, ``SOUL_og_mod3_ext630``
     - ``soul_slopes_std_time_avg_all_b1``
   * - 2
     - 20
     - 209
     - ``SOUL_pyr20x20_...``
     - ``SOUL_og_mod0_bn2``, ``SOUL_og_mod3_bn2``
     - ``..._b2``
   * - 3
     - 13
     - 90
     - ``SOUL_pyr13x13_...``
     - ``SOUL_og_mod0_bn3``, ``SOUL_og_mod3_bn3``
     - ``..._b3``
   * - 4
     - 10
     - 54
     - ``SOUL_pyr10x10_...``
     - ``SOUL_og_mod0_bn4``, ``SOUL_og_mod3_bn4``
     - ``..._b4``

- Optical gains cover seeing 0.4 to 1.4"; aliasing slopes 0.45 to 1.45" and modulation
  0 to 6 λ/D.
- ``modal_psd_aliasing_b1`` to ``_b4``: simulated aliasing PSDs.
- ``LBTelabVibrationsNew``: vibrations measured at the telescope, 5 to 80 Hz. Used by all the
  SOUL configurations.
- ``LBTelabVibrations_2019``: same data with a wrong normalization, 2.84 times higher in RMS.
  Not used by any configuration: do not use it.
- ``SOUL_OPTG``: optical gain cube, used for a comparison plot in ``Total_Variance.py``.

Not used by any configuration: ``SOUL_og_mod0``, ``SOUL_og_mod3`` and
``SOUL_pyr40x40_..._mn500_...`` (500 modes; the last one is used by the tests),
``FLAO_pyr30x30_...``, ``SOUL_ALIAS``, ``modal_psd_all_SOUL``, and
``slopes_rms_time_avg_all_SOUL``, which has no HDU 1 and cannot be read as
``sigma_slopes``.

.. _data_files-andes-in-srcfile_fitsandes:

ANDES, in ``src/file_fits/ANDES/``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 8 8 8 24 40 29

   * - Binning
     - Sub-aps
     - Modes
     - Propagation coefficients
     - Optical gains
     - Aliasing slopes
   * - 1
     - 100
     - 4000
     - ``ANDES_pyr100x100_...``
     - ``ANDES_og_mod0``, ``ANDES_og_mod4``
     - ``slopes_std_time_avg_all``
   * - 2
     - 50
     - 1600
     - **missing**
     - ``ANDES_og_bn2_mod0``, ``ANDES_og_bn2_mod3``
     - ``slopes_bn2_std_time_avg_all``
   * - 4
     - 25
     - 400
     - **missing**
     - ``ANDES_og_bn4_mod0``, ``ANDES_og_bn4_mod3``
     - ``slopes_bn4_std_time_avg_all``

- Only binning 1 is complete.
- ``ANDES_og_wl1200_*`` and ``ANDES_og_bn2_wl1200_*``: optical gains at 1200 nm, not used by
  any configuration.
- **Seeing axis:** the files with ``bn2``, ``bn4`` or ``wl1200`` were computed at a zenith
  angle of 30° (see their FITS header) and list the seeing along the line of sight,
  0.44 to 1.31". The aliasing slopes of all binnings come from simulations at 30° too, but
  list the seeing **at zenith**: multiply it by 1.09 (airmass^(3/5)) to get the value along
  the line of sight. The convention of ``ANDES_og_mod0`` and ``ANDES_og_mod4`` is not recorded.
- ``slopes_bn2_*`` and ``slopes_bn4_*``: simulated at 800 nm with L0 = 50 m, no noise and
  perfect correction of 1600 and 400 modes. Their RMS can decrease when the seeing
  increases, because the optical gain decreases too. The budget divides it by the optical
  gain, and the ratio always increases with seeing. SOUL binnings 3 and 4 behave in a
  similar way.
- ``morfeo_windshake8ms_psd_2022_1k``: wind shake, 0.25 to 250 Hz.
- ``modal_psd_aliasing``: simulated aliasing PSD for binning 1, in nm²/Hz, without optical
  gain compensation. Simulation: seeing 0.8" at zenith, zenith angle 30°, L0 = 50 m, three
  layers at 8 m/s, modulation 3 λ/D, sensing at 800 nm, 500 Hz, no sensor noise.

.. _data_files-adding-a-new-system-or-configuration:

Adding a new system or configuration
------------------------------------

You need, for each binning:

1. the noise propagation coefficients, or the reconstruction matrix;
2. two optical gain files, at modulation radii that bracket the one you will use;
3. the aliasing slopes, for at least two modulation radii and two seeing values;
4. optionally, a wind shake PSD.

All of them must refer to the same number of sub-apertures, sensing wavelength, modal
basis and slope definition. The code cannot check this.

This example writes the three files in the right format:

.. code-block:: python

   import numpy as np
   from astropy.io import fits

   # p: (n_modes,), noise propagation coefficients
   fits.writeto("NEW_noise_prop_coeff.fits", p)

   # og: (n_seeing, n_modes), one file for each modulation radius
   fits.HDUList([fits.PrimaryHDU(og), fits.ImageHDU(seeing)]).writeto("NEW_og_mod3.fits")

   # rms: (n_mod, n_seeing)
   data = np.stack([np.broadcast_to(seeing, rms.shape), rms])
   fits.HDUList([fits.PrimaryHDU(data), fits.ImageHDU(modulation)]).writeto("NEW_slopes.fits")

Then copy the YAML file closest to your case and
:doc:`update it <configuration>`.

**Never open FITS files in a text editor**: saving them destroys the data.

.. _data_files-how-the-files-are-generated:

How the files are generated
---------------------------

``speculaconfig/`` contains SPECULA configurations for calibrations like the SOUL ones. They
do not reproduce the files in the repository as they are:

.. list-table::
   :header-rows: 1
   :widths: 29 60

   * - File
     - Computes
   * - ``soul_main.yml``
     - Base simulation: telescope, atmosphere, pyramid, detector
   * - ``calib_pupdata.yml``
     - Positions of the pupils on the detector
   * - ``calib_sn.yml``
     - Slope null
   * - ``calib_im.yml``
     - Interaction matrix in diffraction-limited conditions
   * - ``calib_simpc.yml``
     - Interaction matrix in partial correction, for the optical gains
   * - ``calib_aliasing.yml``
     - Aliasing: modes reconstructed from the slopes after a perfect correction of the controlled modes. ``sigma_slopes`` needs the RMS of the slopes instead
   * - ``compute_iffs.py``
     - Influence functions and modal basis
   * - ``main_soul_data_generator.py``
     - Runs the ``calib_*`` steps for several sub-apertures, modulations and seeing values

The optical gain of mode *i* is the projection of the partial-correction interaction
matrix :math:`D_{pc}` on the diffraction-limited one :math:`D`:

.. math::

   \rho_i = \frac{(D_{pc}^T D)_{ii}}{(D^T D)_{ii}}

Use this folder **as a reference, not as a ready-made pipeline**:

- it needs SPECULA and a GPU (``specula.init(0)``);
- ``main_soul_data_generator.py`` calls two files that are not in the repository,
  ``calib_corrvec.yml`` and ``calib_simpc_nofit.yml``;
- it covers 10, 20 and 40 sub-apertures with 54, 120 and 660 modes, not the cases in the
  tables above;
- its outputs go to ``speculaconfig/calib/``, one file for each configuration. The code
  that assembles them in the formats above is not in the repository;
- there is no equivalent for ANDES.
