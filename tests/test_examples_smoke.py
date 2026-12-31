#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import matplotlib
import numpy as np
from scipy import integrate

matplotlib.use("Agg")

from examples import plot_psds
from examples.plot_psds import plot_system_psds
from examples.verify_aliasing_energy import verify_aliasing_energy
from src.config_utils import resolve_binning_config
from src.Functions import (
    compute_optical_gain,
    double_interpolation_sigma_slope,
    extract_propagation_coefficients,
    load_parameters,
    read_sigma_slopes,
)


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@contextmanager
def repo_root_cwd():
    previous_cwd = os.getcwd()
    os.chdir(REPO_ROOT)
    try:
        yield
    finally:
        os.chdir(previous_cwd)


class TestExampleScriptsSmoke(unittest.TestCase):
    """Smoke tests for the example scripts."""

    def test_plot_system_psds_runs_without_display(self):
        with patch("matplotlib.pyplot.show") as mock_show:
            with repo_root_cwd():
                result = plot_system_psds(mode_index=0, plot_inputs=False, show_plot=False,
                                          gain_value=0.2, n_modes=10)

        mock_show.assert_not_called()
        self.assertIsInstance(result, dict)
        self.assertEqual(result["mode_index"], 0)
        self.assertIn("psd_total", result)
        self.assertGreater(result["var_alias_out"], 0.0)

    def test_verify_aliasing_energy_runs_without_display(self):
        with patch("matplotlib.pyplot.show") as mock_show:
            with repo_root_cwd():
                result = verify_aliasing_energy()

        mock_show.assert_not_called()
        self.assertIsInstance(result, dict)
        self.assertIn("var_from_psd_total", result)
        self.assertGreater(result["var_from_psd_total"], 0.0)


class TestExampleScriptsPhysics(unittest.TestCase):
    """Variance conservation and PSD units in the example scripts."""

    def test_aliasing_variance_from_slopes_matches_psd_integral(self):
        with repo_root_cwd():
            result = verify_aliasing_energy()

        self.assertAlmostEqual(
            result["var_from_psd_total"] / result["var_from_slopes_total"], 1.0, delta=0.01)

    def test_plot_system_psds_variances_are_integrals_over_hz_of_nm2_per_hz(self):
        mode, n_modes = 3, 10

        # Keep the library output (PSD in nm^2/(rad/s), omega axis) seen by the script
        captured = {}
        library_temporal_variance = plot_psds.temporal_variance

        def spy(*args):
            output = library_temporal_variance(*args)
            captured["psd_out"], captured["omega"] = np.real(output[2]), args[-1]
            return output

        with repo_root_cwd():
            with patch.object(plot_psds, "temporal_variance", side_effect=spy):
                result = plot_system_psds(mode_index=mode, show_plot=False, gain_value=0.2,
                                          n_modes=n_modes, plot_transfer_functions=False)

            # Expected input aliasing variance: sigma_slope^2 * p_m / rho_m^2
            param = resolve_binning_config(load_parameters("params_SOUL.yaml"))
            seeing = param["atmosphere"]["seeing"]
            modulation_radius = param["wavefront_sensor"]["modulation_radius"]
            data = param["data"]
            slopes, seeing_axis, radius_axis = read_sigma_slopes(data["sigma_slopes"])
            sigma_slope = double_interpolation_sigma_slope(
                radius_axis, seeing_axis, slopes, modulation_radius, seeing)
            p_coeff = extract_propagation_coefficients(data["reconstruction_matrix"])
            optical_gain = compute_optical_gain(
                *data["optical_gain_models"], seeing, modulation_radius,
                actuators_number=n_modes)

        expected_temp_out = integrate.simpson(captured["psd_out"][mode], x=captured["omega"])
        self.assertAlmostEqual(result["var_temp_out"] / expected_temp_out, 1.0, delta=1e-10)

        expected_alias_in = sigma_slope ** 2 * p_coeff[mode] / optical_gain[mode, 0] ** 2
        self.assertAlmostEqual(result["var_alias_in"] / expected_alias_in, 1.0, delta=0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
