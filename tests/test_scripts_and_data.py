#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data-file, aliasing and run-script checks.

Run from the repository root with:
    python -m pytest tests/test_scripts_and_data.py -q
"""

import contextlib
import copy
import glob
import io
import os
import re
import runpy
import unittest
from unittest.mock import patch

import matplotlib
import numpy as np
from astropy.io import fits
from scipy import integrate

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import src.Functions as functions
from examples.verify_aliasing_energy import verify_aliasing_energy
from src.config_utils import resolve_binning_config
from src.plots import check


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def repo_path(*parts):
    return os.path.join(REPO_ROOT, *parts)


@contextlib.contextmanager
def repo_root_cwd():
    """The YAML files and the scripts use paths relative to the repository root."""
    previous_cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(previous_cwd)


class TestSigmaSlopesFiles(unittest.TestCase):
    """Integrity of the aliasing slope files."""

    def test_all_sigma_slopes_files_are_consistent(self):
        andes = sorted(glob.glob(repo_path("src", "file_fits", "ANDES", "slopes*std*.fits")))
        soul = sorted(glob.glob(repo_path("src", "file_fits", "LBT", "soul_slopes*.fits")))
        # Guard against a vacuous pass if files are moved or renamed
        self.assertGreaterEqual(len(andes), 3)
        self.assertGreaterEqual(len(soul), 4)

        for path in andes + soul:
            with self.subTest(file=os.path.basename(path)):
                data, seeing, radius = functions.read_sigma_slopes(path)

                self.assertEqual(seeing.ndim, 1)
                self.assertEqual(radius.ndim, 1)
                self.assertGreaterEqual(seeing.size, 2)
                self.assertGreaterEqual(radius.size, 2)
                self.assertEqual(data.shape, (2, radius.size, seeing.size))
                self.assertTrue(np.all(np.diff(seeing) > 0), seeing)
                self.assertTrue(np.all(np.diff(radius) > 0), radius)
                self.assertTrue(np.all((seeing >= 0.3) & (seeing <= 2.0)), seeing)
                # Same seeing axis for every modulation radius
                np.testing.assert_array_equal(data[0], np.tile(seeing, (radius.size, 1)))

                rms = data[1]
                self.assertTrue(np.all(np.isfinite(rms)))
                self.assertTrue(np.all((rms > 0) & (rms < 2)), (rms.min(), rms.max()))

    def test_andes_slopes_over_optical_gain_increase_with_seeing(self):
        # Worse seeing: larger aliasing, i.e. larger slope RMS referred to the input (sigma/rho)
        seeing_values = np.linspace(0.5, 1.2, 15)
        for binning, n_modes in ((2, 1600), (4, 400)):
            with self.subTest(binning=binning):
                data, seeing_axis, radius_axis = functions.read_sigma_slopes(repo_path(
                    "src", "file_fits", "ANDES", f"slopes_bn{binning}_std_time_avg_all.fits"))
                og_files = [repo_path("src", "file_fits", "ANDES",
                                      f"ANDES_og_bn{binning}_mod{mod}.fits") for mod in (0, 3)]
                with fits.open(og_files[1]) as hdul:
                    self.assertEqual(hdul[0].data.shape[1], n_modes)  # (seeing, modes)

                ratio = np.array([
                    functions.double_interpolation_sigma_slope(
                        radius_axis, seeing_axis, data, 3.0, seeing)
                    / functions.compute_optical_gain(*og_files, seeing, 3.0)
                    for seeing in seeing_values])

                self.assertTrue(np.all(np.diff(ratio) > 0), ratio)


class TestAliasingCheck(unittest.TestCase):
    """src.plots.check() on SOUL binning 4."""

    def test_variance_from_slopes_matches_psd_integral(self):
        with repo_root_cwd():
            param = functions.load_parameters("params_SOUL.yaml")
            param["control"]["bin"] = 4
            param = resolve_binning_config(param)
            data = param["data"]
            n_modes = param["control"]["n_modes"]
            seeing = param["atmosphere"]["seeing"]
            modulation_radius = param["wavefront_sensor"]["modulation_radius"]
            t_0 = param["control"]["sampling_time"]
            omega = 2 * np.pi * np.logspace(
                param["frequency_ranges"]["temporal_freqs_min"], np.log10(0.5 / t_0),
                param["frequency_ranges"]["temporal_freqs_n"])
            radial_order = functions.radial_order_from_n_modes(
                functions.reconstructed_modes_number(data["reconstruction_matrix"]))
            c_optg = functions.compute_optical_gain(
                *data["optical_gain_models"], seeing, modulation_radius,
                actuators_number=n_modes)

            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                check(data["reconstruction_matrix"], param["telescope"]["telescope_diam"],
                      seeing, modulation_radius, n_modes, functions.DEFAULT_ALIASING_ALPHA,
                      omega, param["atmosphere"]["wind_speed"], radial_order,
                      param["guide_star"]["magn"], c_optg, data["sigma_slopes"])

        def printed(label):
            match = re.search(re.escape(label) + r":\s*\[?\s*([0-9.eE+-]+)", output.getvalue())
            self.assertIsNotNone(match, f"'{label}' not found in:\n{output.getvalue()}")
            return float(match.group(1))

        from_slopes = printed("ALIASING VARIANCE (OPEN LOOP)")
        from_psd = printed("ALIASING VARIANCE FROM PSD (OPEN LOOP)")

        self.assertGreater(from_slopes, 0.0)
        self.assertAlmostEqual(from_psd / from_slopes, 1.0, delta=0.01)


class TestPassataAliasingVariance(unittest.TestCase):
    """End-to-end (PASSATA) aliasing variance returned by the example script."""

    def test_total_is_psd_integral_over_optical_gain_squared(self):
        with repo_root_cwd():
            with contextlib.redirect_stdout(io.StringIO()):
                result = verify_aliasing_energy()

            param = functions.load_parameters("params_ANDES.yaml")
            with fits.open("src/file_fits/ANDES/modal_psd_aliasing.fits") as hdul:
                table = np.array(hdul[0].data, dtype=float)

            freq_hz = table[:, 0]
            n_modes = min(param["control"]["n_modes"], table.shape[1] - 1)
            rho = functions.compute_optical_gain(
                *param["data"]["optical_gain_models"], param["atmosphere"]["seeing"],
                param["wavefront_sensor"]["modulation_radius"],
                actuators_number=n_modes)[:, 0]

        # The frequency column is in Hz: it cannot exceed the loop Nyquist frequency
        self.assertTrue(np.all(np.diff(freq_hz) > 0))
        self.assertLessEqual(freq_hz[-1], 0.5 / param["control"]["sampling_time"] * 1.001)

        # Trapezoidal rule, unlike the Simpson rule of the script
        variance = integrate.trapezoid(table[:, 1:n_modes + 1], x=freq_hz, axis=0)
        expected = np.sum(variance / rho ** 2)

        self.assertGreater(expected, 0.0)
        self.assertAlmostEqual(result["var_passata_total"] / expected, 1.0, delta=0.01)


class TestTotalVarianceScripts(unittest.TestCase):
    """Run the top-level scripts on a reduced SOUL binning 4 configuration."""

    SCRIPTS = (("Total_Variance.py", "params_SOUL.yaml"),
               ("Total_variance_SOUL.py", "params_Total_variance_SOUL.yaml"))
    N_MODES = 10

    def tearDown(self):
        plt.close("all")

    def _run_script(self, script, yaml_name):
        param = functions.load_parameters(repo_path(yaml_name))
        param["control"]["bin"] = 4
        # resolve_binning_config takes n_modes from the binning table
        param["binning_configs"][4]["n_modes"] = self.N_MODES
        param["control"].update(gain_mode="fixed", gain_n=1, gain_value=0.3)
        del param["control"]["gain_block_sizes"]
        param["frequency_ranges"]["temporal_freqs_n"] = 100
        param["display"]["enabled"] = True

        # The script imports load_parameters from the module when it runs,
        # so it picks up the patched attribute.
        with repo_root_cwd():
            with patch.object(functions, "load_parameters",
                              side_effect=lambda *a, **k: copy.deepcopy(param)) as loader:
                with patch("matplotlib.pyplot.show"):
                    with contextlib.redirect_stdout(io.StringIO()):
                        namespace = runpy.run_path(repo_path(script), run_name="__main__")

        loader.assert_called_once_with(yaml_name)
        return namespace, param

    def test_fixed_scalar_gain_runs_with_display(self):
        for script, yaml_name in self.SCRIPTS:
            with self.subTest(script=script):
                namespace, _ = self._run_script(script, yaml_name)

                self.assertTrue(namespace["display"])
                np.testing.assert_array_equal(namespace["gain_"], np.full(self.N_MODES, 0.3))
                self.assertTrue(np.all(np.isfinite(namespace["var_total_CL"])))

    def test_optical_gains_and_radial_order(self):
        for script, yaml_name in self.SCRIPTS:
            with self.subTest(script=script):
                namespace, param = self._run_script(script, yaml_name)

                with repo_root_cwd():
                    expected = functions.compute_optical_gain(
                        *param["binning_configs"][4]["optical_gain_models"],
                        param["atmosphere"]["seeing"],
                        param["wavefront_sensor"]["modulation_radius"],
                        actuators_number=self.N_MODES, modulation_radii=(0, 3))

                self.assertEqual(namespace["n_actuators"], self.N_MODES)
                np.testing.assert_allclose(namespace["c_optg"], expected, rtol=1e-12)
                # 54 reconstructed modes: n(n+3)/2 = 54 gives n = 9
                self.assertEqual(namespace["maximum_radial_order"], 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
