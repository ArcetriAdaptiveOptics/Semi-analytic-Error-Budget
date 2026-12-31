# Theory: what the code computes

The method is that of
[Agapito & Pinna 2019](https://doi.org/10.1117/1.JATIS.5.4.049001) (JATIS 5(4),
049001), called "the paper" below. This page gives the equations as implemented,
the function where each one lives (in `src/Functions.py` unless stated otherwise),
and [where the code differs from the paper](#differences-from-the-paper).

The hybrid pyramid + FACS budget is described in
[facs.md](facs.md).

## Overview

The wavefront is expanded on modes, and each mode *i* has its own control loop. The
total residual variance is (eq. 6)

$$\sigma^2_{tot} = \sigma^2_{fit} + \sigma^2_{temp} + \sigma^2_{noise} + \sigma^2_{alias}$$

Fitting is a closed formula. Each of the other terms is an input PSD filtered by a
closed-loop transfer function, integrated over frequency and summed over the
corrected modes:

$$\sigma^2 = \sum_i \int |H^i(\omega)|^2 \, PSD^i(\omega) \, d\omega$$

| Term | Input PSD | Transfer function | Function |
|---|---|---|---|
| Fitting | - | - | `fitting_variance` |
| Temporal | turbulence + vibrations | rejection, $H_r$ | `temporal_variance` |
| Measurement noise | white | noise, $H_n$ | `measure_variance` |
| Aliasing | flat, then $\omega^{-17/3}$ | noise, $H_n$ | `aliasing_variance` |

The approach is semi-analytic: optical gains, noise propagation coefficients and the
RMS of the aliasing slopes come from end-to-end simulations and are read from files.

**Units.** Variances are in nm² of wavefront. PSDs are one-sided, in nm²/(rad/s), and
are integrated over $\omega = 2\pi f$ with Simpson's rule, from
10^`temporal_freqs_min` Hz to Nyquist.

## Transfer functions

`transfer_funct`, `build_transfer_function` (eq. 4-5)

With $z = e^{j\omega T}$, plant $P(z)$ and controller $C(z)$:

$$H_r = \frac{1}{1 + C P} \qquad H_n = \frac{C P}{1 + C P}$$

$$C(z) = \frac{g\,z}{z-1} \qquad P(z) = \frac{num(z)}{den(z)}\, z^{-d}$$

where $d$ is `total_delay` in frames and $num/den$ is 1 by default.

**Optical gain.** The optical gain $\rho_i$ (`c_optg`) is not in the loop. It divides
the noise and aliasing PSDs by $\rho_i^2$ instead. The paper puts it in the WFS
transfer function. The two are equivalent if

$$g_{code} = \rho_i \, g_{paper}$$

This has two consequences:

- The gain in this code is the **effective loop gain**. It cannot be compared directly
  with the integrator gains in Tables 2-4 of the paper.
- One gain shared by a block of modes means that all of them have the same effective
  loop gain, i.e. that optical gains are compensated mode by mode.

## Fitting error

`fitting_variance` (eq. 7)

$$\sigma^2_{fit} = 0.2778 \, N^{-0.9} \left(\frac{D}{r_0}\right)^{5/3} \left(\frac{500}{2\pi}\right)^2 \; \mathrm{nm}^2$$

$N$ is `n_modes`. The coefficients were computed for the LBT adaptive secondary mirror
with Karhunen-Loève modes; the same values are used for ANDES.

## Temporal error

`turbulence_psd`, `load_PSD_windshake`, `temporal_variance` (eq. 8)

$$\sigma^2_{temp} = \sum_i \int |H_r^i|^2 \left(PSD^i_{turb} + PSD^i_{vib}\right) d\omega$$

- **Turbulence:** Zernike temporal PSDs from the von Kármán spatio-temporal covariance
  in `arte`, starting from tip, for one frozen-flow layer. Corrected modes are treated
  as if they had the PSD of the Zernike mode with the same index, as in the paper.
- **Vibrations:** a measured or simulated PSD, normally tip and tilt only. It is
  interpolated on the frequency grid of the run and rescaled to keep its variance.

`main_saeb.py` reports turbulence and vibrations separately.

## Measurement noise

`flux_for_frame_for_pixel`, `compute_slope_noise_variance`, `measure_variance`
(eq. 10-14)

The noise goes from pixels to slopes to modes:

$$\sigma^2_{I} = F^2 (n + b + d) + \sigma_e^2$$

$$\sigma^2_{s} = \frac{\sum_k x_k^2\,\sigma^2_{I}}{\left(\sum_k |x_k|\, n\right)^2}$$

$$\sigma^2_{w,i} = \frac{p_i \, \sigma^2_s}{\rho_i^2} \qquad p_i = (R R^T)_{ii}$$

- $n$: photons per pixel per frame, the same for all pixels (the formula is in
  [configuration.md](configuration.md#guide_star)); $b$, $d$: background and dark
  current; $\sigma_e$: read-out noise; $F$: excess noise factor.
- $x_k$: `slope_computer_weights`.
- $R$: reconstruction matrix, computed in diffraction-limited conditions.

The PSD of $w_i$ is white over the frequency range of the run.

**Slope definition.** The weights must match the signal used to compute $R$:

- `[1, 1, 1, 1]`: classical slopes, normalized by the flux per sub-aperture (four
  pixels). $\sigma^2_s = \sigma^2_I / (4 n^2)$, as in eq. 12.
- `[1, 0, 0, 0]`: normalized intensities, where each pixel is a signal, normalized by
  the mean intensity **per pixel**. $\sigma^2_s = \sigma^2_I / n^2$. This is the
  SPECULA convention (`slopes_from_intensity`). It is why the denominator contains
  $|x_k|$ and is not the total flux of eq. 12.

## Aliasing error

`k_coeff_aliasing`, `aliasing_psd_from_coeffs`, `aliasing_variance` (eq. 15)

The paper takes the aliasing PSD of each mode from simulations. Here only the RMS of
the aliasing slopes, $\sigma_{sa}$, comes from simulations. It is interpolated in
seeing and modulation radius, and the PSD has an analytic shape:

$$PSD^i_{alias}(\omega) = \frac{p_i\,k'}{\rho_i^2} \cdot \begin{cases} \omega_0^{-17/3} & \omega \le \omega_0 \\ \omega^{-17/3} & \omega > \omega_0 \end{cases}$$

$$\omega_0 = 2\pi\,(n_{max}+1)\,\frac{V}{D}$$

- $k'$ is set so that, before the optical gain, the integral of the PSD is
  $p_i\,\sigma^2_{sa}$. If the knee is above Nyquist the PSD is flat.
- $n_{max}$ is the radial order of the last reconstructed mode
  (`radial_order_from_n_modes`): 9, 12, 19 and 35 for 54, 90, 209 and 630 modes, 88 for
  4000. The number of reconstructed modes is the size of the
  `reconstruction_matrix` file, not `n_modes`, which is the number of corrected modes. The
  knee is the same for all modes and does not change if only some of them are corrected.
- Using $p_i$ assumes that aliasing slopes are uncorrelated between sub-apertures, as
  noise is.

**Position of the knee.** Eq. 9 has a factor 0.3, but it is the cut-off of a single
turbulence mode. Aliasing comes from all the modes beyond the last corrected one, which
have higher cut-offs. The simulated PSDs (`modal_psd_aliasing*.fits`) support a factor
of 1: fitting it gives 0.98 for ANDES (one layer, 8 m/s) and 0.7 to 1.2 for SOUL, when
its four layers (2, 4, 6 and 25 m/s with Cn2 fractions 0.70, 0.06, 0.14 and 0.10) are
summed. The flat + $-17/3$ shape remains approximate: the simulated PSDs already
decrease below the knee.

## Optical gains

`compute_optical_gain`, `final_soul_optical_gain`, `optical_gain_mode_scaling`

$\rho_i$ is the ratio between the sensitivity of the pyramid in operation and in the
diffraction-limited conditions of its calibration. It is at most about 1 and decreases
as the residual grows. Two sources are supported:

- `optical_gain_models`: linear interpolation in seeing and modulation radius, for each
  mode.
- `optical_gain_cube` (SOUL): interpolation in binning and magnitude, then in mode.

$\rho_i$ does not depend on the residual found by the budget: there is no iteration
between the two. In `main_saeb.py` with `binning_configs`, $\rho_i$ is also scaled down
when fewer modes are corrected than in the optical gain table.

## Gain optimization

`optimize_gain_blocks`

For each block of modes, the code evaluates the residual variance on a grid of gains
(step 0.05) and keeps the minimum. Modes are independent, so blocks are optimized
separately. The grid stops at a fraction of the integrator stability limit
([configuration.md](configuration.md#choosing-the-loop-gain)).

## Strehl ratio

`scripts/main_saeb.py` estimates it with the Maréchal approximation at
`display.wavelength_nm`:

$$SR = \exp\left[-\left(\frac{2\pi\,\sigma_{tot}}{\lambda}\right)^2\right]$$

It is not reliable for large residuals.

## Differences from the paper

| Topic | Paper | Code |
|---|---|---|
| Optical gain | Inside the loop | Outside the loop; equivalent with $g_{code} = \rho_i g_{paper}$ |
| Optical gain value | From an initial guess of the total residual | From seeing and modulation radius, or binning and magnitude |
| Turbulence PSD | Asymptotic laws with cut-off $0.3(n_i+1)V/D$ (eq. 9) | Von Kármán covariance, one layer |
| Slope normalization | Total flux | Flux weighted by $\lvert x_k\rvert$, to include normalized intensities |
| Aliasing PSD | Simulated for each mode | Analytic shape, simulated slope RMS |
| Gain stability | Checked for each configuration | Sweep limited by the known integrator limits |

## Not included

- Non-common path aberrations and anisoplanatism, as in the paper.
- Correlations between modes and between error terms.
- Pyramid non-linearity beyond the modal optical gain.
- Central obstruction.
