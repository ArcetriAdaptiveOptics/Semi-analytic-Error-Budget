.. _facs-hybrid-budget-pyramid--full-aperture-tiptilt-sensor-facs:

Hybrid budget: pyramid + full-aperture tip/tilt sensor (FACS)
=============================================================

``Total_Variance_FACS.py`` computes the budget of a system with two sensors:

- the **pyramid** corrects the higher-order (HO) modes;
- a **Full-Aperture Centroid Sensor** (FACS) measures tip and tilt. It is a 1x1
  Shack-Hartmann: a weighted center of gravity (WCoG) of the PSF of the whole pupil.

.. code-block:: bash

   python Total_Variance_FACS.py   # reads params_ANDES_FACS.yaml

The functions are in ``src/facs_functions.py`` and the tests in
``tests/test_facs_functions.py``. The YAML keys are in
:ref:`configuration-facs-tiptilt-sensor`, the output in
:ref:`scripts-total_variance_facspy`.

.. _facs-total-variance:

Total variance
--------------

.. math::

   \sigma^2_{tot} = \sigma^2_{fit}(N_{HO}) + \sum_{i \in HO}\left(\sigma^2_{temp} + \sigma^2_{noise} + \sigma^2_{alias}\right)_{pyr} + \sigma^2_{temp,TT} + \sigma^2_{noise,TT}

with :math:`N_{HO}` = ``n_modes`` - 2.

.. _facs-higher-orders-pyramid:

Higher orders: pyramid
----------------------

The standard budget (:doc:`theory`) runs unchanged on all ``control.n_modes``
modes, then tip and tilt (modes 0 and 1) are discarded.

.. _facs-tiptilt-facs:

Tip/tilt: FACS
--------------

Tip and tilt have their own closed loop, with independent gain, sampling time and delay.
The input is the same turbulence and wind shake as for the pyramid.

**Spot.** The FACS sees the long-exposure PSF left by the HO correction, computed with
MASTSEL (``longExposurePsf``) from this residual phase PSD:

- inside the control radius :math:`f_c = \sqrt{N_{HO}/\pi}/D` it is flat, with the HO temporal
  + noise + aliasing variance;
- outside :math:`f_c` it has a von Kármán shape, scaled to the HO fitting variance.

The PSF is integrated over pixels of side :math:`\lambda/(n_{samp} D)`. Light outside the
window of ``n_pixels`` x ``n_pixels`` is lost.

**Centroid noise.** The mean and variance of each pixel come from MASTSEL
(``meanVarPixelThr``). The WCoG gain is calibrated numerically on the same PSF, with a
push-pull of ±0.05 pixel, and scales the centroid noise.

**Conversion to wavefront.** A tilt of :math:`a` nm RMS corresponds to an angle

.. math::

   \theta\,[\mathrm{arcsec}] = \frac{4\,a\,10^{-9}}{D} \cdot 206265

**Not needed.** There is no optical gain, because the FACS is linear, and no aliasing
term, because aliasing is neglected.

**Photons.** With ``flux_mode: shared`` the two sensors split the same band; with
``independent`` they use different bands.

.. _facs-gain:

Gain
----

The FACS gain is chosen by a sweep, as for the pyramid blocks: minimum variance, up to
``gain_max_margin`` times the integrator stability limit. With ``params_ANDES_FACS.yaml`` the
optimum is expected at that upper bound, so the result depends on the margin you choose.

.. _facs-limitations:

Limitations
-----------

- The in-band residual is assumed spatially flat. If it is concentrated at low spatial
  frequencies, more halo falls inside the FACS window.
- FACS aliasing and the frame-to-frame motion of the speckles are neglected: only the
  long-exposure PSF is used.
- The FACS flux uses the full circular pupil, :math:`\pi D^2/4`, without central obstruction.
