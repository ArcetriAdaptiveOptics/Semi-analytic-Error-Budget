# Scripts: which one to run

Run everything **from the repository root**, because data paths in the YAML files are
relative to it. If Python cannot find the `src` package, install the repository once
with `pip install -e .`.

| I want to... | Run |
|---|---|
| Compute the budget of one configuration | [`scripts/main_saeb.py`](#scriptsmain_saebpy) |
| Get more diagnostic plots for ANDES or SOUL | [`Total_Variance.py`](#total_variancepy-and-total_variance_soulpy) |
| Compute the SOUL budget with a switch for vibrations | [`Total_variance_SOUL.py`](#total_variancepy-and-total_variance_soulpy) |
| Use a full-aperture sensor for tip/tilt | [`Total_Variance_FACS.py`](#total_variance_facspy) |
| Compare the budget with LUCI observations | [`SOUL_LUCI2.py`](#soul_luci2py) |
| Look at PSDs or optical gains, optimize a leaky integrator | [`examples/`](#examples) |

If in doubt use `main_saeb.py`: it takes the YAML file as an argument and is not affected
by the main SOUL issues listed in
[Known inconsistencies](configuration.md#known-inconsistencies).

To run without opening windows, put `MPLBACKEND=Agg` before the command:

```bash
MPLBACKEND=Agg python scripts/main_saeb.py params_SOUL.yaml
```

## `scripts/main_saeb.py`

```bash
python scripts/main_saeb.py params_SOUL.yaml
```

- **Input:** a YAML file. A relative path is searched from the repository root.
- **Prints:** variance (nm²) and RMS (nm) of each term and of the total. Wind shake is
  listed separately from the temporal error of the turbulence. This summary is
  printed only if `display.enabled` is true.
- **Plots:** a summary figure and, with `block_optimization`, the gain sweep.
- **Saves:** nothing.
- **Time:** about 25 s for SOUL with 630 modes on a 10-core laptop.

It can also be called from Python, which returns all the results:

```python
from scripts.main_saeb import run

result = run("params_SOUL.yaml", return_std=True)
print(result["std_total"], result["sr_estimation"])
```

| Key | Content |
|---|---|
| `std_fit`, `std_temp`, `std_vibr`, `std_alias`, `std_meas`, `std_total` | RMS in nm |
| `std_tt` | RMS in nm of modes 0 and 1, all terms except fitting |
| `sr_estimation` | Strehl ratio at `display.wavelength_nm` (default 2200 nm) |

With `return_std=False`, the default, the keys start with `var_` and are in nm². The
command line option `--return-std` only changes this returned dictionary, so it has no
visible effect from a terminal.

## `Total_Variance.py` and `Total_variance_SOUL.py`

```bash
python Total_Variance.py
python Total_variance_SOUL.py
```

- **Input:** a fixed YAML file for each script. In `Total_Variance.py`, choose it with
  `system = "SOUL"` or `system = "ANDES"` at the top of the script.
- **Prints:** RMS (nm) of each term, in open and closed loop. Here the temporal error
  **includes** wind shake, unlike in `main_saeb.py`.
- **Plots:** both show variance versus mode and the gain sweep. `Total_Variance.py` also
  shows transfer functions, PSDs and a comparison of optical gains.
- **Saves:** nothing.

## `Total_Variance_FACS.py`

```bash
python Total_Variance_FACS.py
```

- **Input:** `params_ANDES_FACS.yaml`.
- **Prints:** RMS (nm) of the pyramid terms (tip/tilt excluded), of the FACS tip/tilt
  terms and of the total, then the FACS loop and spot parameters.
- **Plots and saves:** nothing.

If the output says that the best FACS gain is at the top of the sweep, the gain is
limited by `gain_max_margin` and not by the noise.

## `SOUL_LUCI2.py`

```bash
python SOUL_LUCI2.py
```

Runs `main_saeb` for the LUCI observations in `data/LBT/Table_CAT_LUCI_DX_SKY.sav` and
compares the results with the measured Strehl ratio and tip/tilt residual.

> **Warning:** each run overwrites the files in `results/LBT/`, which are tracked by
> git.

The options are variables at the top of the script:

| Variable | Meaning |
|---|---|
| `analysis_mode` | `"all"`: one run for each group of observations with the same star, binning and frame rate, using the median seeing and magnitude. `"single"`: only the observation `tn_target`, set further down in the script. |
| `use_ao_seeing` | `True` uses the seeing estimated from AO data, `False` the DIMM seeing. |
| `force_bin1` | Runs all the cases with binning 1. |
| `force_bin1_keep_modes` | With `force_bin1`, corrects the number of modes of the original binning instead of 630. |

- **Input:** the `.sav` table and `params_Total_variance_SOUL_LUCI2.yaml` as a template
  ([which keys are overwritten](configuration.md#which-file-is-read-by-which-script)).
- **Saves** in `results/LBT/`: `SAEB_results_all_groups.csv` and `.fits`,
  `SR_LUCI_vs_SR_ESTIMATION_by_binning.png` and
  `TT_residual_comparison_by_binning.png`; or `SAEB_results_single_TN.csv` and `.fits`
  in `"single"` mode. The last YAML file used is left in `tmp/LBT/`.
- **Two Strehl estimates:** `SR_SAEB` is at the wavelength of the observation
  (`LAMBDA_LUCI`), `SR_ESTIMATION` at `display.wavelength_nm`. Use `SR_SAEB` to
  compare with the measured `SR_LUCI`: the plot uses the other one, see
  [Known inconsistencies](configuration.md#known-inconsistencies). A value of -1 in the
  input columns means "not available".

It needs `pandas`, which is not in `requirements.txt`.

## Examples

| Script | What it does | Input |
|---|---|---|
| `examples/plot_psds.py` | Input and output PSDs of one mode. The RMS values it prints are wrong at present. Mode, gain and number of modes are arguments of `plot_system_psds`, set at the end of the file. | `params_SOUL.yaml` |
| `examples/plot_optical_gains.py` | Optical gains versus mode and versus seeing | `params_ANDES.yaml` |
| `examples/verify_aliasing_energy.py` | Compares the aliasing variance from the slopes, from the analytic PSD and from the simulated PSD | `params_ANDES.yaml` |
| `examples/optimization_leaky_multimode_multiseeing.py` | Optimizes gain and forgetting factor of a leaky integrator for several modes, seeing values and magnitudes. Saves figures in `figures/` and Excel tables in `tables/`. | `params_mod3_bin2.yaml` |
| `examples/plot_optical_gains_leaky.py` | Optical gains for several modulation radii, with figures and Excel tables | A YAML file that is not in the repository |

The last two **do not run as they are**, because an input file is missing. The third
runs, but its comparison is not valid at present. See
[Known inconsistencies](configuration.md#known-inconsistencies).

## Tests

```bash
pip install pytest
pytest
```

The suite takes less than a minute. The same tests run on GitHub for every pull
request, on Linux, macOS and Windows.

## Generating the input data

`speculaconfig/` contains reference SPECULA configurations for the SOUL calibrations. They
are incomplete and are not required to compute a budget, see
[data_files.md](data_files.md#how-the-files-are-generated).
