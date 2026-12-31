# Data files

The FITS files in `src/file_fits/` hold the quantities that the budget takes from
end-to-end simulations or measurements. This page describes their format, lists the
files in the repository and explains how to add a new system.

The YAML keys that point to them are in [configuration.md](configuration.md#data); how
they enter the equations is in [theory.md](theory.md).

## Formats

Shapes are given in NumPy order. "HDU 0" is the primary HDU.

### Noise propagation coefficients: `reconstruction_matrix`

| HDU | Shape | Content |
|---|---|---|
| 1 if present, otherwise 0 | `(n_modes,)` | $p_i = (R R^T)_{ii}$ |
| | or `(n_modes, n_slopes)` | The matrix $R$: the code computes $p_i$ |

Units are nm² of wavefront per unit of slope variance. The slopes must follow the
convention set by [`slope_computer_weights`](theory.md#measurement-noise).

All the files in the repository contain the vector, not the matrix.

### Optical gains: `optical_gain_models`

One file for each modulation radius.

| HDU | Shape | Content |
|---|---|---|
| 0 | `(n_seeing, n_modes)` | Optical gain, not squared |
| 1 | `(n_seeing,)` | Seeing in arcsec |

- The two files of a pair must have the same seeing axis.
- `n_modes` must be at least the number of corrected modes.
- The name must contain the modulation radius as `modN`, e.g. `SOUL_og_mod3_bn2.fits`.

### Optical gains: `optical_gain_cube` (SOUL only)

| HDU | Shape | Content |
|---|---|---|
| 0 | - | Empty |
| 1 | `(11,)` | Magnitudes, 7.5 to 17.5 |
| 2 | `(4,)` | Binning, 1 to 4 |
| 3 | `(6,)` | Mode indices: 0, 4, 7, 50, 100, 300 |
| 4 | `(6, 4, 11)` | Optical gain (mode, binning, magnitude) |

The cube contains zeros where a mode was not corrected. The code interpolates linearly
towards them, so the gains beyond the last non-zero mode are too low, and the run stops
only where a gain is exactly 0. Stay within these limits:

| Binning | Modes | Magnitude |
|---|---|---|
| 1 | up to 301 | up to 13.5 |
| 2 | up to 101 | up to 15.5 |
| 3, 4 | up to 51 | up to 16.5 |

### Aliasing slopes: `sigma_slopes`

| HDU | Shape | Content |
|---|---|---|
| 0 | `(2, n_mod, n_seeing)` | `[0]`: seeing in arcsec, repeated for each modulation; `[1]`: RMS of the aliasing slopes |
| 1 | `(n_mod,)` | Modulation radius in λ/D, in any order |

HDU 1 is mandatory. Any further plane in HDU 0 is ignored.

### Wind shake and vibrations: `windshake_psd`

| HDU | Shape | Content |
|---|---|---|
| 0 | `(1 + n_modes, n_freq)` | `[0]`: frequency in Hz; `[1]`, `[2]`: PSD of tip and tilt in nm²/Hz |

The code converts it to rad/s, interpolates it on the frequencies of the run, sets it to
zero outside its range and rescales it to keep the original variance.

### Modal aliasing PSD: `modal_psd_alias`

| HDU | Shape | Content |
|---|---|---|
| 0 | `(n_freq, 1 + n_modes)` | Column 0: frequency in Hz; other columns: PSD of each mode in nm²/Hz, without optical gain |

Note that frequency is on the **rows** here, unlike in the wind shake file. It is used
only for a comparison plot.

## Files in the repository

Names follow this scheme, for example
`SOUL_pyr40x40_wl750_fv2.1_ma3_bn1_mn630_noise_prop_coeff.fits`:

| Part | Meaning |
|---|---|
| `pyr40x40` | Sub-apertures |
| `wl750` | Sensing wavelength in nm |
| `fv2.1` | Field of view in arcsec |
| `ma3`, `mod3` | Modulation radius in λ/D |
| `bn1`, `b1` | Detector binning |
| `mn630` | Number of modes |
| `slInten` | Slopes are normalized intensities |

### SOUL, in `src/file_fits/LBT/`

| Binning | Sub-aps | Modes | Propagation coefficients | Optical gains | Aliasing slopes |
|---|---|---|---|---|---|
| 1 | 40 | 630 | `SOUL_pyr40x40_..._mn630_...` | `SOUL_og_mod0_ext630`, `SOUL_og_mod3_ext630` | `soul_slopes_std_time_avg_all_b1` |
| 2 | 20 | 209 | `SOUL_pyr20x20_...` | `SOUL_og_mod0_bn2`, `SOUL_og_mod3_bn2` | `..._b2` |
| 3 | 13 | 90 | `SOUL_pyr13x13_...` | `SOUL_og_mod0_bn3`, `SOUL_og_mod3_bn3` | `..._b3` |
| 4 | 10 | 54 | `SOUL_pyr10x10_...` | `SOUL_og_mod0_bn4`, `SOUL_og_mod3_bn4` | `..._b4` |

- Optical gains cover seeing 0.4 to 1.4"; aliasing slopes 0.45 to 1.45" and modulation
  0 to 6 λ/D.
- `modal_psd_aliasing_b1` to `_b4`: simulated aliasing PSDs.
- `LBTelabVibrations_2019`: used by the Total_variance_SOUL and LUCI2 configurations.
  `LBTelabVibrationsNew`: used by `params_SOUL.yaml`, with an RMS about 2.8 times lower.
  Both cover only 5 to 80 Hz.
- `SOUL_OPTG`: optical gain cube, used for a comparison plot in `Total_Variance.py`.

Not used by any configuration: `SOUL_og_mod0`, `SOUL_og_mod3` and
`SOUL_pyr40x40_..._mn500_...` (500 modes; the last one is used by the tests),
`FLAO_pyr30x30_...`, `SOUL_ALIAS`, `modal_psd_all_SOUL`, and
`slopes_rms_time_avg_all_SOUL`, which has no HDU 1 and cannot be read as
`sigma_slopes`.

### ANDES, in `src/file_fits/ANDES/`

| Binning | Sub-aps | Modes | Propagation coefficients | Optical gains | Aliasing slopes |
|---|---|---|---|---|---|
| 1 | 100 | 4000 | `ANDES_pyr100x100_...` | `ANDES_og_mod0`, `ANDES_og_mod4` | `slopes_std_time_avg_all` |
| 2 | 50 | 1600 | **missing** | `ANDES_og_bn2_mod0`, `ANDES_og_bn2_mod3` | `slopes_bn2_std_time_avg_all` |
| 4 | 25 | 400 | **missing** | `ANDES_og_bn4_mod0`, `ANDES_og_bn4_mod3` | `slopes_bn4_std_time_avg_all` |

- Only binning 1 is complete.
- `ANDES_og_wl1200_*` and `ANDES_og_bn2_wl1200_*`: optical gains at 1200 nm, not used by
  any configuration.
- **Seeing axis:** the files with `bn2`, `bn4` or `wl1200` were computed at a zenith
  angle of 30° (see their FITS header) and list the seeing along the line of sight,
  0.44 to 1.31". Set `atmosphere.seeing` accordingly. Which convention the aliasing slopes
  follow is not recorded in their files.
- `slopes_bn2_*` and `slopes_bn4_*`: simulated at 800 nm with L0 = 50 m, no noise and
  perfect correction of 1600 and 400 modes. Their RMS can decrease when the seeing
  increases, because the optical gain decreases too. The budget divides it by the optical
  gain, and the ratio always increases with seeing. SOUL binnings 3 and 4 behave in a
  similar way.
- `morfeo_windshake8ms_psd_2022_1k`: wind shake, 0.25 to 250 Hz.
- `modal_psd_aliasing`: simulated aliasing PSD for binning 1.

## Adding a new system or configuration

You need, for each binning:

1. the noise propagation coefficients, or the reconstruction matrix;
2. two optical gain files, at modulation radii that bracket the one you will use;
3. the aliasing slopes, for at least two modulation radii and two seeing values;
4. optionally, a wind shake PSD.

All of them must refer to the same number of sub-apertures, sensing wavelength, modal
basis and slope definition. The code cannot check this.

This example writes the three files in the right format:

```python
import numpy as np
from astropy.io import fits

# p: (n_modes,), noise propagation coefficients
fits.writeto("NEW_noise_prop_coeff.fits", p)

# og: (n_seeing, n_modes), one file for each modulation radius
fits.HDUList([fits.PrimaryHDU(og), fits.ImageHDU(seeing)]).writeto("NEW_og_mod3.fits")

# rms: (n_mod, n_seeing)
data = np.stack([np.broadcast_to(seeing, rms.shape), rms])
fits.HDUList([fits.PrimaryHDU(data), fits.ImageHDU(modulation)]).writeto("NEW_slopes.fits")
```

Then copy the YAML file closest to your case and
[update it](configuration.md).

**Never open FITS files in a text editor**: saving them destroys the data.

## How the files are generated

`speculaconfig/` contains SPECULA configurations for calibrations like the SOUL ones. They
do not reproduce the files in the repository as they are:

| File | Computes |
|---|---|
| `soul_main.yml` | Base simulation: telescope, atmosphere, pyramid, detector |
| `calib_pupdata.yml` | Positions of the pupils on the detector |
| `calib_sn.yml` | Slope null |
| `calib_im.yml` | Interaction matrix in diffraction-limited conditions |
| `calib_simpc.yml` | Interaction matrix in partial correction, for the optical gains |
| `calib_aliasing.yml` | Aliasing: modes reconstructed from the slopes after a perfect correction of the controlled modes. `sigma_slopes` needs the RMS of the slopes instead |
| `compute_iffs.py` | Influence functions and modal basis |
| `main_soul_data_generator.py` | Runs the `calib_*` steps for several sub-apertures, modulations and seeing values |

The optical gain of mode *i* is the projection of the partial-correction interaction
matrix $D_{pc}$ on the diffraction-limited one $D$:

$$\rho_i = \frac{(D_{pc}^T D)_{ii}}{(D^T D)_{ii}}$$

Use this folder **as a reference, not as a ready-made pipeline**:

- it needs SPECULA and a GPU (`specula.init(0)`);
- `main_soul_data_generator.py` calls two files that are not in the repository,
  `calib_corrvec.yml` and `calib_simpc_nofit.yml`;
- it covers 10, 20 and 40 sub-apertures with 54, 120 and 660 modes, not the cases in the
  tables above;
- its outputs go to `speculaconfig/calib/`, one file for each configuration. The code
  that assembles them in the formats above is not in the repository;
- there is no equivalent for ANDES.
