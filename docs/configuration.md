# Configuration files

Every run is described by one YAML file (`params_*.yaml`). This page lists each
key, its unit, and the scripts that use it.

- [Which file is read by which script](#which-file-is-read-by-which-script)
- [General rules](#general-rules)
- [Sections](#sections): `telescope`, `atmosphere`, `wavefront_sensor`,
  `guide_star`, `data`, `plant`, `frequency_ranges`, `control`, `display`
- [Choosing the loop gain](#choosing-the-loop-gain)
- [Detector binning: `binning_configs`](#detector-binning-binning_configs)
- [Controller optimization: `optimization`](#controller-optimization-optimization)
- [FACS tip/tilt sensor](#facs-tiptilt-sensor)
- [Keys that have no effect](#keys-that-have-no-effect)
- [Known inconsistencies](#known-inconsistencies)

## Which file is read by which script

| Script | YAML file |
|---|---|
| `scripts/main_saeb.py` | Given on the command line. `params_mod4_integral.yaml`, `params_mod4_polynomial.yaml` and `params_mod3_bin2.yaml` do not run at present, see [Known inconsistencies](#known-inconsistencies) |
| `Total_Variance.py` | `params_SOUL.yaml` or `params_ANDES.yaml`, chosen by the variable `system` at the top of the script |
| `Total_variance_SOUL.py` | `params_Total_variance_SOUL.yaml` |
| `Total_Variance_FACS.py` | `params_ANDES_FACS.yaml` |
| `SOUL_LUCI2.py` | `params_Total_variance_SOUL_LUCI2.yaml`, used as a template (see below) |
| `examples/optimization_leaky_multimode_multiseeing.py` | `params_mod3_bin2.yaml` |

`SOUL_LUCI2.py` runs `main_saeb` once per observation. For each one it overwrites
`atmosphere.seeing`, `guide_star.magn`, `control.bin`, `control.sampling_time` and
`plant.total_delay` (1 frame if the sampling time is at least 1.67 ms, otherwise 2).
Values of these keys in the template are therefore ignored. Depending on the options
at the top of the script, it can also change `n_modes` in `binning_configs`.

## General rules

- **Paths** in `data` are relative to the directory you run from. Run the scripts
  from the repository root.
- **Exponential notation:** write `2.0e-3` or `0.002`, not `2e-3`. PyYAML reads a
  number in exponential notation as a float only if it has both a decimal point and a signed exponent;
  `2e-3` and `6e9` are loaded as text. `flux_photons: 6e9` works because the code
  converts that key explicitly; most other keys are not converted.
- **Mode numbering** starts at 0: modes 0 and 1 are tip and tilt.
- **Fixed in the code**, not in the YAML: a single turbulence layer at the ground,
  an on-axis source, the fitting coefficient (0.2778; 0.28 in the controller
  optimization code) and the aliasing PSD slope (-17/3).

## Sections

"Total_Variance scripts" below means `Total_Variance.py` and `Total_variance_SOUL.py`.

### `telescope`

| Key | Unit | Meaning |
|---|---|---|
| `telescope_diam` | m | Pupil diameter. No central obstruction is modelled. |

### `atmosphere`

| Key | Unit | Meaning |
|---|---|---|
| `seeing` | arcsec | Seeing at 500 nm. Converted to r0 = 0.9759 λ / seeing. |
| `outer_scale` | m | von Kármán outer scale L0. |
| `wind_speed` | m/s | Speed of the single layer. Sets the turbulence PSD and the knee frequency of the aliasing PSD. |

### `wavefront_sensor`

| Key | Unit | Meaning |
|---|---|---|
| `number_of_sub` | - | Sub-apertures across the diameter. Sets the photons per sub-aperture. |
| `modulation_radius` | λ/D | Modulation radius of the run. Optical gains and aliasing slopes are interpolated at this value. |
| `value_for_F_excess_noise` | - | Excess noise factor F as a standard deviation (1.414 for an EMCCD). The code uses F². |
| `sky_backgr` | e-/pixel/frame | Sky background. |
| `dark_curr` | e-/pixel/frame | Dark current, **per frame** and not per second. |
| `noise_readout` | e- RMS/pixel | Read-out noise. |

`sky_backgr` and `dark_curr` do not scale with the sampling time or binning: update
them by hand when you change either.

### `guide_star`

| Key | Unit | Meaning |
|---|---|---|
| `flux_photons` | ph/s/m² | Flux of a **magnitude 0** star, including total throughput. |
| `magn` | mag | Guide star magnitude. |

The photons per pixel per frame are

$$n_{pix} = \frac{1}{4}\, F_0\, T\, \left(\frac{D}{N_{sub}}\right)^2 10^{-m/2.5}$$

with $F_0$ = `flux_photons`, $T$ = `sampling_time`, $D$ = `telescope_diam`,
$N_{sub}$ = `number_of_sub` and $m$ = `magn`. The factor 1/4 is the four pyramid
pixels of each sub-aperture. `flux_photons` is **per square metre**: do not multiply
it by the collecting area.

### `data`

| Key | Content |
|---|---|
| `reconstruction_matrix` | Reconstruction matrix R (2D), or directly the vector of noise propagation coefficients diag(R Rᵀ) (1D). Needs at least `n_modes` coefficients. |
| `sigma_slopes` | RMS of the aliasing slopes versus modulation radius and seeing. |
| `optical_gain_models` | Two files, `[low, high]`: modal optical gains versus seeing at two modulation radii. |
| `optical_gain_cube` | Alternative to the above, SOUL only: optical gains versus mode, binning and magnitude. |
| `windshake_psd` | Tip/tilt PSD of wind shake and vibrations. |
| `modal_psd_alias` | Simulated modal aliasing PSD. Used only for a comparison plot in `Total_Variance.py` with `system = "ANDES"`; it never enters the error budget. |

- **Optical gains:** give either `optical_gain_models` or `optical_gain_cube`. If both
  are present, the Total_Variance scripts stop with an error, while `main_saeb.py`
  uses `optical_gain_models` without warning. To use the cube with a `binning_configs`
  table, remove `optical_gain_models` from the table entries too.
- **File names matter:** `main_saeb.py` and the optimization code read the modulation
  radius from the `modN` part of the optical gain file name (`..._mod3.fits` means
  3 λ/D). Keep it when you add files.
- **Extrapolation:** seeing and modulation radius outside the tabulated range are
  linearly extrapolated without warning.
- **No wind shake:** in `main_saeb.py`, remove `windshake_psd` or set it to `""`. The
  other scripts need a file; `Total_variance_SOUL.py` can switch it off with
  `display.enable_PSD_vibr: false`.

### `plant`

| Key | Unit | Meaning |
|---|---|---|
| `numerator`, `denominator` | - | Coefficients of the plant transfer function in z, highest power first. `[1]` and `[1]` mean no dynamics other than the delay. |
| `total_delay` | frames | Total loop delay (WFS + RTC + DM), an integer. Gain sweeps accept only 1 to 4. |

### `frequency_ranges`

| Key | Unit | Meaning |
|---|---|---|
| `temporal_freqs_min` | log10(Hz) | **Exponent** of the lowest frequency: `-3` means 10⁻³ Hz. |
| `temporal_freqs_n` | - | Number of logarithmically spaced frequencies. |

The highest frequency is always Nyquist, 1/(2 `sampling_time`).

### `control`

| Key | Unit | Meaning |
|---|---|---|
| `n_modes` | - | Number of corrected modes, including tip and tilt. |
| `sampling_time` | s | Loop sampling time. |
| `slope_computer_weights` | - | Weights of the four pyramid pixels in the noise formula: `[1, 1, 1, 1]` for classical slopes, `[1, 0, 0, 0]` for intensity-based slopes. |
| `bin` | - | Detector binning. Selects the entry of `binning_configs` or the binning in `optical_gain_cube`. Always required by the Total_Variance scripts. Alone it does **not** change the photons per pixel. |
| `gain_*` | - | See the next section. |

### `display`

| Key | Default | Used by | Meaning |
|---|---|---|---|
| `enabled` | `true` | `main_saeb.py`, Total_Variance scripts (required there) | Show the plots. |
| `summary_modes_to_plot` | `null` | `main_saeb.py` | List of modes in the summary plot; `null` selects them automatically. |
| `wavelength_nm` | 2200 | `main_saeb.py` | Wavelength (nm) of the Strehl ratio estimate. |
| `enable_PSD_vibr` | required | `Total_variance_SOUL.py` | `false` sets the wind shake PSD to zero. |

## Choosing the loop gain

These rules apply to an integrator controller. `control.gain_mode` selects the policy:

| `gain_mode` | Behaviour | Available in |
|---|---|---|
| `block_optimization` | One gain per block of modes, chosen to minimize the residual variance. **Recommended.** | All main scripts; the only one accepted by `Total_Variance_FACS.py` |
| `fixed` | Gains given in the YAML | `main_saeb.py`, Total_Variance scripts |
| `legacy_sweep` | Older sweep with separate tip/tilt and higher-order gains | Total_Variance scripts |

If `gain_mode` is missing it is inferred: `gain_block_sizes` gives
`block_optimization`, `gain_value` or `gain_vector` gives `fixed`. With only `gain_n`, a
single number above 1 gives `legacy_sweep`, anything else `fixed`. Setting it explicitly
is clearer.

`legacy_sweep` optimizes the gains only with `gain_n: 1`. With `gain_n` equal to
`n_modes` it applies a linear ramp of gains across the modes, without optimization.

### `block_optimization`

```yaml
gain_mode: block_optimization
gain_min: 0.01
gain_max_margin: 0.8          # optional, default 0.8
gain_block_sizes: [2, null]   # tip/tilt, then all the remaining modes
```

- `gain_block_sizes`: number of modes in each block. The sizes must add up to
  `n_modes`; a final `null` takes all the remaining modes.
- `gain_max_margin`: the sweep goes from `gain_min` up to this fraction of the
  integrator stability limit. The default 0.8 keeps a gain margin of at least 1.9 dB.
- The grid step is fixed at 0.05, starting from `gain_min`, so the optimum is quantized
  and the last gain can be up to 0.05 below the limit.
- Do not set `gain_value` or `gain_vector` as well: `main_saeb.py` stops with an error,
  the other scripts may ignore them silently.

| `total_delay` (frames) | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Stability limit | 2.0 | 1.0 | 0.618 | 0.445 |

The limits assume a plant that is a pure delay. They are not recomputed if you change
`plant.numerator` or `plant.denominator`.

### `fixed`

```yaml
gain_mode: fixed
gain_value: [0.5, 0.3]
gain_n:     [2, 3998]         # modes using each gain, must add up to n_modes
```

`main_saeb.py` also accepts three shorter forms: a single number in `gain_value`; a
`gain_vector` with one gain per mode; or `gain_n: 1` with `gain_min`, which applies
`gain_min` to all modes.

The Total_Variance scripts accept only the list form, and also in this mode they require
`gain_min` (not used) and a `total_delay` between 1 and 4.

## Detector binning: `binning_configs`

This optional table lets you change binning by editing only `control.bin`. The entry
whose key matches `control.bin` overwrites the values in the other sections:

| Key in the entry | Overwrites |
|---|---|
| `n_modes` | `control.n_modes` |
| `n_subapert` | `wavefront_sensor.number_of_sub` |
| `reconstruction_matrix`, `sigma_slopes`, `modal_psd_alias`, `optical_gain_models`, `optical_gain_cube` | The same key in `data` |

- When the table is present, **editing `control.n_modes` has no effect** if the entry
  defines `n_modes`. Edit the entry instead.
- `sampling_time`, `total_delay`, noise and background are not part of the table.
- The run stops if `control.bin` has no matching entry.

If an entry has fewer `n_modes` than its optical gain files, `main_saeb.py` lowers the
optical gains to account for the larger residual, using the tables of the other
binnings. The Total_Variance scripts do not apply this correction.

## Controller optimization: `optimization`

Read by `src/initialization_utils.py`, used by the leaky integrator example. The
section is
required there and ignored by the main scripts. The example works only with
`ctrl_type: 3`; the other types are accepted by the library but no script uses them.

| Key | Meaning |
|---|---|
| `ctrl_type` | `1` integrator, `2` generic polynomial (IIR) controller, `3` leaky integrator |
| `order` | `[numerator, denominator]` polynomial orders. Required for `ctrl_type: 2`. |

For types 1 and 3, the starting gain is the first element of `control.gain_value`, or
`control.gain_min` if absent; `gain_min` is always required and the upper bound is 1.
For type 3, `control.forgetting_factor` sets the starting forgetting factor (default
0.8, bounds 0.7 to 1).

## FACS tip/tilt sensor

Read only by `Total_Variance_FACS.py`. The method is described in
[facs.md](facs.md).
In this script `control.n_modes` still includes tip and tilt, so the pyramid corrects
`n_modes` - 2 modes.

**`wavefront_sensor_facs`**

| Key | Unit | Meaning |
|---|---|---|
| `value_for_F_excess_noise`, `sky_backgr`, `dark_curr`, `noise_readout` | as `wavefront_sensor` | FACS detector. |
| `wavelength` | nm | Sensing wavelength. |
| `flux_mode` | - | `shared` (default): same band, split by a beamsplitter. `independent`: separate band, photometry from `guide_star_facs`. |
| `flux_split` | - | Fraction of the flux sent to FACS, between 0 and 1 excluded. The pyramid keeps the rest. Only for `shared`. |
| `n_pixels` | pixel | Side of the window around the spot. |
| `n_samp` | pixel per λ/D | Detector sampling, an integer of at least 2 (2 is Nyquist). |
| `fwhm_weight_pix` | pixel | FWHM of the Gaussian centroid weight. |
| `threshold`, `order`, `npoints` | - | Passed to MASTSEL `meanVarPixelThr`. `-.inf` means no threshold. |

**`guide_star_facs`**: `flux_photons` and `magn`, defined as in `guide_star`. Required
only for `flux_mode: independent`.

**`control_facs`** (optional)

| Key | Default |
|---|---|
| `sampling_time` | `control.sampling_time` |
| `total_delay`, in FACS frames | `plant.total_delay`. Required if the FACS sampling time differs from the pyramid's. |
| `gain_max_margin` | `control.gain_max_margin` |

The FACS gain cannot be set: it is always chosen by a sweep.

## Keys that have no effect

These appear in some files but do not change any result: `telescope.collect_area`,
`system.name`, `display.show_legacy_plots`, `wavefront_sensor.modal_radius_andes` and
`wavefront_sensor.modal_radius_soul`.

## Known inconsistencies

Open issues found while writing this page. Remove each entry when it is fixed.

**They change the results**

- **SOUL optical gains in the Total_Variance scripts.** `Total_Variance.py` and
  `Total_variance_SOUL.py` assume that the optical gain files are at 0 and 4 λ/D, but
  the SOUL files are at 0 and 3. At 0.8" seeing and 3 λ/D
  the optical gains come out 6% (bin 1) to 13% (bin 4) too low on average, which
  overestimates the noise and aliasing PSDs at the loop input. `main_saeb.py` and
  `SOUL_LUCI2.py` are not affected. `Total_Variance_FACS.py` has the same fixed values:
  correct for the present ANDES files, wrong for the `bn2` and `bn4` ones.
- **Knee of the aliasing PSD: radial order.** The knee depends on the last corrected
  radial order: 9, 12, 19 and 35 for 54, 90, 209 and 630 modes, 88 for 4000. No script
  gets it right in all cases:
  - `radial_order_from_n_modes`, used by `main_saeb.py`, counts piston among the modes and
    returns one order less. The effect found on the aliasing RMS is about 1 nm at most.
  - `Total_Variance.py` and `Total_variance_SOUL.py` always use 35 for SOUL, which is right
    only for bin 1. At low loop frequency they underestimate aliasing (bin 4, 170 Hz, gain
    0.3, delay 2: 93 instead of 131 nm).
  - `Total_Variance.py` for ANDES and `Total_Variance_FACS.py` always use 88.

  The fixed values were meant for runs where `n_modes` is reduced only to study a few
  modes.
- **Knee of the aliasing PSD: factor 0.3.** The code uses (n_max+1) V/D. A factor 0.3,
  as in eq. 9 of [Agapito & Pinna 2019](https://doi.org/10.1117/1.JATIS.5.4.049001),
  is under discussion. The effect on the aliasing RMS is below 1 nm at 1500 Hz, but
  grows at low loop frequency (SOUL bin 4, 100 Hz, delay 1: 85 to 121 nm with gain 0.2,
  120 to 135 nm with gain 0.5). The simulated PSDs in `modal_psd_aliasing*.fits` do not
  settle it: they are not flat below the knee and half of their variance is at a few Hz,
  but their steep slope starts above the present knee for V = 8 m/s. The wind speed of
  those simulations is not recorded in the files.
- **Knee above Nyquist.** If (n_max+1) V/D is higher than half the loop frequency, the
  normalization of the aliasing PSD fails and the variance can even be negative. No
  configuration in the repository reaches this.
- **Strehl plot of `SOUL_LUCI2.py`.** `SR_LUCI_vs_SR_ESTIMATION_by_binning.png` compares
  the measured Strehl ratio with `sr_estimation`, which is always at 2200 nm because
  the YAML does not set `display.wavelength_nm`. In the results in the repository 12 of the
  16 observations plotted are at 1646 nm, so their estimate is too high. The `SR_SAEB` column uses the right wavelength.

**They stop the run or mislead**

- **`legacy_sweep` with `gain_n: 1` in `Total_Variance.py`** fails with a `TypeError`:
  the tip/tilt call to `find_best_gain` uses argument names that do not exist.
- **Missing data files.** `params_mod4_integral.yaml` and
  `params_mod4_polynomial.yaml` point to `slopes_rms_time_avg_all.fits`, and
  `params_mod3_bin2.yaml` to a `reconstruction_matrix`, that are not in the repository.
- **Incomplete gain sections.** In `main_saeb.py`, `params_mod4_polynomial.yaml` stops
  because `gain_min` is commented out, and `params_mod3_bin2.yaml` because `gain_n` is a
  list without `gain_value`.
- **More than two gain blocks in `Total_variance_SOUL.py`** give an `IndexError`: the
  messages it prints assume only tip/tilt and higher orders.
- **`Total_Variance.py` with `optical_gain_cube`** fails at the last plot, after printing
  the results.
- **Units in plots.** The summary figure labels PSDs as nm²/Hz, but they are in
  nm²/(rad/s). `plot_psd_vibr_soul` divides by 2π twice.
- **`examples/plot_psds.py`** prints RMS values too low by a factor √(2π) ≈ 2.5: it
  integrates PSDs in nm²/(rad/s) over Hz.
- **Fitting coefficient.** 0.2778 in the main scripts, 0.28 in
  `src/initialization_utils.py`. It does not change the optimization, which does not use
  the fitting term.
- **Error message in `main_saeb.py`.** With a scalar `gain_n` above 1 it says that gain
  optimization is not supported, but `block_optimization` is.
- **`examples/verify_aliasing_energy.py`.** The variance from the slopes is multiplied by
  0.25, a factor no longer used in `src/Functions.py`, so it is 4 times lower than the
  PSD integral. The simulated PSD file is read with modes and frequencies swapped, so
  the "PASSATA" column is meaningless.
- **Aliasing check printed by `Total_Variance.py` for SOUL.** The two variances do not
  match (about 283 and 6867 nm²) because `check` in `src/plots.py` computes the PSD with
  the default ANDES slopes. The error budget itself uses the right file.
- **`examples/plot_optical_gains_leaky.py`** reads a YAML file that is not in the
  repository (`config_yaml/sensor_fusion/bin2/params_ModRad_3_bin2_800nm.yaml`).
- **Missing dependencies.** `pandas` (used by `SOUL_LUCI2.py` and by the leaky integrator
  examples) and `openpyxl` (Excel tables of the same examples) are not in
  `requirements.txt`.
- **Corrupted data file.** `src/file_fits/ANDES/slopes_bn4_std_time_avg_all.fits` was
  saved as text at some point and its values are meaningless. It must be replaced with
  the original. No configuration uses it at present.
- **`speculaconfig/main_soul_data_generator.py`** calls `calib_corrvec.yml` and
  `calib_simpc_nofit.yml`, which are not in the repository, and reads `pyr_pc_modes.fits`,
  which no configuration writes. `calib_simpc.yml` has a syntax error (double comma, line
  119).
