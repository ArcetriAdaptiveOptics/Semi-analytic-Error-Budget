# Semi-analytic Error Budget

Error budget of single-conjugate adaptive optics systems with a pyramid wavefront
sensor. Given a telescope, atmosphere, sensor and control loop, it estimates the
residual wavefront error and its breakdown into:

- **fitting** error,
- **temporal** error (turbulence and wind shake),
- **aliasing** error,
- **measurement noise**.

It follows [Agapito & Pinna 2019](https://doi.org/10.1117/1.JATIS.5.4.049001). Optical
gains, noise propagation and aliasing slopes come from end-to-end simulations; the rest
is analytic, so a run takes seconds to minutes. Configurations for SOUL (LBT) and ANDES
(ELT) are included.

## Installation

Python 3.11 or 3.12 is recommended: these are the versions tested.

```bash
git clone https://github.com/ArcetriAdaptiveOptics/Semi-analytic-Error-Budget.git
cd Semi-analytic-Error-Budget
pip install -e .
```

## Quick start

From the repository root:

```bash
python scripts/main_saeb.py params_SOUL.yaml
```

This prints the RMS of each error term and shows the summary plots. To change the
system, copy a `params_*.yaml` file, edit it and pass its name instead.

From Python:

```python
from scripts.main_saeb import run

result = run("params_SOUL.yaml", return_std=True)
print(result["std_total"])   # total residual, nm RMS
```

## Documentation

The full documentation is at
[semi-analytic-error-budget.readthedocs.io](https://semi-analytic-error-budget.readthedocs.io/en/latest/).

| Page | Read it to |
|---|---|
| [Installation](https://semi-analytic-error-budget.readthedocs.io/en/latest/installation.html) | Install the code, run it and build the documentation |
| [Scripts](https://semi-analytic-error-budget.readthedocs.io/en/latest/scripts.html) | Choose which script to run and see what it produces |
| [Configuration](https://semi-analytic-error-budget.readthedocs.io/en/latest/configuration.html) | Edit the YAML files |
| [Theory](https://semi-analytic-error-budget.readthedocs.io/en/latest/theory.html) | Know the equations, assumptions and differences from the paper |
| [Data files](https://semi-analytic-error-budget.readthedocs.io/en/latest/data_files.html) | Understand the FITS files or add a new system |
| [FACS](https://semi-analytic-error-budget.readthedocs.io/en/latest/facs.html) | Use a full-aperture sensor for tip/tilt |
| [API reference](https://semi-analytic-error-budget.readthedocs.io/en/latest/api.html) | Look up functions and their arguments |

Before using the results, check the
[known inconsistencies](https://semi-analytic-error-budget.readthedocs.io/en/latest/configuration.html#configuration-known-inconsistencies).

## Repository layout

| Path | Content |
|---|---|
| `scripts/main_saeb.py` | Main entry point |
| `Total_Variance*.py`, `Total_variance_SOUL.py`, `SOUL_LUCI2.py` | Specific analyses |
| `params_*.yaml` | Configurations |
| `src/` | Library: physics in `Functions.py`, plots in `plots.py`, FACS in `facs_functions.py` |
| `src/file_fits/` | Input data for SOUL and ANDES |
| `examples/` | Small standalone examples |
| `speculaconfig/` | SPECULA configurations for the SOUL calibrations |
| `tests/` | Test suite, run with `pytest` |

## License

See [LICENSE](LICENSE).
