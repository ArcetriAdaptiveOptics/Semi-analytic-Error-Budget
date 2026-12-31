#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unit tests for src/Functions.py.

Run from the repository root with either:
    python -m pytest test/test_functions.py -v
or:
    python -m unittest discover -s test
"""

import os
import tempfile
import unittest
from unittest.mock import patch, MagicMock

import numpy as np
from astropy.io import fits
from scipy import integrate as scipy_integrate


from src.Functions import (
    DEFAULT_ALIASING_ALPHA,
    _load_gain_grid,
    aliasing_psd_from_coeffs,
    build_integrator_controller_polynomials,
    compute_optical_gain,
    compute_k_prime,
    compute_noise_PSD_intermediate,
    compute_slope_noise_variance,
    extract_propagation_coefficients,
    flux_for_frame_for_pixel,
    funct_d2,
    fitting_variance,
    func_out,
    integrate_function,
    interpolate_vector,
    load_parameters,
    load_PSD_windshake,
    omega_0,
    optical_gain_mode_scaling,
    PSD_final_alias,
    radial_order_from_n_modes,
    read_sigma_slopes,
    reconstructed_modes_number,
    resize_psd_like,
    seeing_to_r0,
    total_variance,
    transfer_funct,
    turbulence_psd,
    find_best_gain
)

# Absolute path to the repository root (parent of this test/ directory)
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# funct_d2
# ---------------------------------------------------------------------------

class TestFunctD2(unittest.TestCase):
    """funct_d2 builds the delay-block denominator polynomial d2 = z^T_total."""

    def test_length_equals_T_total_plus_one(self):
        # The polynomial z^n has n+1 coefficients
        for n in range(1, 6):
            self.assertEqual(len(funct_d2(n)), n + 1)

    def test_leading_coefficient_is_one(self):
        for n in range(1, 5):
            self.assertEqual(funct_d2(n)[0], 1.0)

    def test_remaining_coefficients_are_zero(self):
        # All coefficients below the leading one must be zero (pure delay)
        result = funct_d2(4)
        np.testing.assert_array_equal(result[1:], np.zeros(4))

    def test_returns_ndarray(self):
        self.assertIsInstance(funct_d2(3), np.ndarray)


# ---------------------------------------------------------------------------
# fitting_variance
# ---------------------------------------------------------------------------

class TestFittingVariance(unittest.TestCase):
    """fitting_variance = coeff * N_act^(-0.9) * (D/r0)^(5/3)  [Eq. 7]."""

    @staticmethod
    def _formula(coeff, n_act, D, r0):
        wavelength = 500e-9  # Reference wavelength for r0 in meters
        rad2_to_nm2 = (wavelength * 1e9 / (2 * np.pi)) ** 2
        return coeff * n_act ** (-0.9) * (D / r0) ** (5 / 3) * rad2_to_nm2

    def test_unit_inputs_return_coefficient(self):
        # With N=1, D=1, r0=1 the formula reduces to just 'coeff'
        rad2_to_nm2 = (500e-9 * 1e9 / (2 * np.pi)) ** 2
        for coeff in (0.1, 0.2778, 1.0):
            self.assertAlmostEqual(
                fitting_variance(coeff, 1, 1.0, 1.0), coeff * rad2_to_nm2, places=12
            )

    def test_matches_analytical_formula(self):
        cases = [
            (0.2778, 2, 38.5, 0.16),
            (0.2778, 1, 10.0, 0.20),
            (0.5,   4,  8.0, 0.12),
        ]
        for coeff, n_act, D, r0 in cases:
            with self.subTest(params=(coeff, n_act, D, r0)):
                self.assertAlmostEqual(
                    fitting_variance(coeff, n_act, D, r0),
                    self._formula(coeff, n_act, D, r0),
                    places=10,
                )

    def test_positive_for_physical_inputs(self):
        self.assertGreater(fitting_variance(0.2778, 2, 38.5, 0.16), 0)


# ---------------------------------------------------------------------------
# func_out
# ---------------------------------------------------------------------------

class TestFuncOut(unittest.TestCase):
    """func_out computes output PSD = |H|^2 * PSD_in  [integrand in Eqs. 8/10/15]."""

    def test_identity_transfer_function(self):
        # |H|^2 = 1 everywhere → output equals input
        H = np.ones(5, dtype=complex)
        PSD = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        np.testing.assert_array_almost_equal(func_out(H, PSD), PSD)

    def test_zero_transfer_function(self):
        H = np.zeros(5, dtype=complex)
        PSD = np.ones(5)
        np.testing.assert_array_almost_equal(func_out(H, PSD), np.zeros(5))

    def test_modulus_squared_applied_correctly(self):
        # |1+1j|^2 = 2, so output must be 2 * PSD_in
        H = np.array([1 + 1j, 1 + 1j])
        PSD = np.array([3.0, 4.0])
        np.testing.assert_array_almost_equal(func_out(H, PSD), 2 * PSD)

    def test_output_has_no_imaginary_part(self):
        # |H|^2 is real; multiplied by a real PSD the result must be real
        H = np.array([0.5 + 0.5j, 1.0 + 2.0j])
        PSD = np.array([1.0, 2.0])
        np.testing.assert_array_almost_equal(np.imag(func_out(H, PSD)), [0.0, 0.0])


# ---------------------------------------------------------------------------
# seeing_to_r0
# ---------------------------------------------------------------------------

class TestSeeingToR0(unittest.TestCase):
    """seeing_to_r0 converts seeing in arcsec to the Fried parameter r0 in meters."""

    def test_typical_seeing_value(self):
        # A seeing of 1.0 arcsec at 500 nm corresponds to about 0.1006 m
        # (using r0 = 0.976 * lambda / seeing_rad)
        r0 = seeing_to_r0(1.0, wavelength=500e-9)
        self.assertAlmostEqual(r0, 0.10064, places=4)

    def test_scales_inversely_with_seeing(self):
        # Doubling the seeing should halve r0
        r0_good_seeing = seeing_to_r0(0.5)
        r0_bad_seeing = seeing_to_r0(1.0)
        self.assertAlmostEqual(r0_good_seeing / r0_bad_seeing, 2.0, places=10)

    def test_scales_linearly_with_wavelength(self):
        # Doubling the wavelength should double r0
        r0_500nm = seeing_to_r0(1.0, wavelength=500e-9)
        r0_1000nm = seeing_to_r0(1.0, wavelength=1000e-9)
        self.assertAlmostEqual(r0_1000nm / r0_500nm, 2.0, places=10)
        
    def test_positive_value(self):
        self.assertGreater(seeing_to_r0(0.8), 0.0)


# ---------------------------------------------------------------------------
# integrate_function
# ---------------------------------------------------------------------------

class TestIntegrateFunction(unittest.TestCase):
    """integrate_function wraps scipy.integrate.simpson."""

    def test_constant_over_unit_interval(self):
        # ∫_0^1 1 dx = 1
        x = np.linspace(0, 1, 1001)
        self.assertAlmostEqual(integrate_function(np.ones_like(x), x), 1.0, places=6)

    def test_linear_function_over_unit_interval(self):
        # ∫_0^1 x dx = 0.5
        x = np.linspace(0, 1, 1001)
        self.assertAlmostEqual(integrate_function(x, x), 0.5, places=6)

    def test_quadratic_function(self):
        # ∫_0^1 x^2 dx = 1/3
        x = np.linspace(0, 1, 10001)
        self.assertAlmostEqual(integrate_function(x ** 2, x), 1 / 3, places=6)

    def test_result_equals_scipy_simpson_directly(self):
        x = np.linspace(0.1, 10.0, 5001)
        f = np.sin(x) ** 2
        self.assertAlmostEqual(
            integrate_function(f, x),
            scipy_integrate.simpson(f, x),
            places=12,
        )


# ---------------------------------------------------------------------------
# resize_psd_like
# ---------------------------------------------------------------------------

class TestResizePsdLike(unittest.TestCase):
    """resize_psd_like zero-pads a vibration PSD to match the atmospheric PSD shape."""

    def test_output_shape_matches_atmo(self):
        atmo = np.ones((5, 100))
        vib  = np.ones((2, 100))
        self.assertEqual(resize_psd_like(atmo, vib).shape, atmo.shape)

    def test_first_rows_are_copied(self):
        atmo = np.zeros((4, 10))
        vib  = np.arange(20).reshape(2, 10).astype(float)
        result = resize_psd_like(atmo, vib)
        np.testing.assert_array_equal(result[:2, :], vib)

    def test_extra_rows_are_zero(self):
        atmo = np.zeros((4, 10))
        vib  = np.ones((2, 10))
        result = resize_psd_like(atmo, vib)
        np.testing.assert_array_equal(result[2:, :], np.zeros((2, 10)))

    def test_same_number_of_rows_is_identity(self):
        atmo = np.zeros((3, 10))
        vib  = np.arange(30).reshape(3, 10).astype(float)
        np.testing.assert_array_equal(resize_psd_like(atmo, vib), vib)


# ---------------------------------------------------------------------------
# omega_0
# ---------------------------------------------------------------------------

class TestOmega0(unittest.TestCase):
    """omega_0 = 2*pi*(N_max+1)*v/D  (AO temporal bandwidth)."""

    @staticmethod
    def _formula(D, v, N):
        return 2 * np.pi * (N + 1) * v / D

    def test_matches_formula(self):
        cases = [(38.5, 8.0, 88), (8.0, 10.0, 20), (1.0, 1.0, 0)]
        for D, v, N in cases:
            with self.subTest(D=D, v=v, N=N):
                self.assertAlmostEqual(omega_0(D, v, N), self._formula(D, v, N), places=12)

    def test_positive(self):
        self.assertGreater(omega_0(38.5, 8.0, 88), 0)

    def test_scales_linearly_with_windspeed(self):
        # Doubling windspeed should double omega_0
        self.assertAlmostEqual(
            omega_0(38.5, 16.0, 88) / omega_0(38.5, 8.0, 88), 2.0, places=12
        )


# ---------------------------------------------------------------------------
# radial_order_from_n_modes
# ---------------------------------------------------------------------------

class TestRadialOrderFromNModes(unittest.TestCase):
    """Order of mode N (tip first, no piston): smallest n with n(n+3)/2 >= N."""

    def test_low_orders_and_system_configurations(self):
        cases = {1: 1, 2: 1, 3: 2, 5: 2, 6: 3,
                 54: 9, 90: 12, 209: 19, 630: 35, 4000: 88}
        for n_modes, order in cases.items():
            with self.subTest(n_modes=n_modes):
                self.assertEqual(radial_order_from_n_modes(n_modes), order)

    def test_boundaries_of_complete_orders(self):
        # Guards against floating-point rounding at exactly complete orders
        for n in range(1, 121):
            n_complete = n * (n + 3) // 2
            with self.subTest(order=n):
                self.assertEqual(radial_order_from_n_modes(n_complete), n)
                self.assertEqual(radial_order_from_n_modes(n_complete + 1), n + 1)

    def test_matches_explicit_mode_list(self):
        # Order n contributes n+1 modes, starting from tip/tilt (n = 1)
        orders = [n for n in range(1, 61) for _ in range(n + 1)]
        for n_modes, order in enumerate(orders, start=1):
            with self.subTest(n_modes=n_modes):
                self.assertEqual(radial_order_from_n_modes(n_modes), order)

    def test_less_than_one_mode_raises(self):
        for n_modes in (0, -1, -10):
            with self.subTest(n_modes=n_modes):
                with self.assertRaises(ValueError):
                    radial_order_from_n_modes(n_modes)

    def test_aliasing_knee_frequency_andes(self):
        # 4000 modes end in order 88: knee at (88+1) V / D
        D, V = 38.5, 8.0
        knee_hz = omega_0(D, V, radial_order_from_n_modes(4000)) / (2 * np.pi)
        self.assertAlmostEqual(knee_hz, 89 * V / D, places=10)


# ---------------------------------------------------------------------------
# reconstructed_modes_number
# ---------------------------------------------------------------------------

class TestReconstructedModesNumber(unittest.TestCase):
    """The number of reconstructed modes is the first axis of the matrix file."""

    def _check_file(self, hdul, expected):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "rec.fits")
            hdul.writeto(path)
            n_modes = reconstructed_modes_number(path)
            self.assertEqual(n_modes, expected)
            self.assertEqual(n_modes, extract_propagation_coefficients(path).size)

    def test_vector_of_propagation_coefficients(self):
        self._check_file(fits.HDUList([fits.PrimaryHDU(np.ones(54))]), 54)

    def test_matrix_counts_modes_not_slopes(self):
        # Shape (n_modes, n_slopes)
        self._check_file(fits.HDUList([fits.PrimaryHDU(np.ones((54, 200)))]), 54)

    def test_data_in_first_extension(self):
        hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.ones((54, 200)))])
        self._check_file(hdul, 54)

    def test_soul_bin1_file(self):
        path = os.path.join(
            REPO_ROOT, "src", "file_fits", "LBT",
            "SOUL_pyr40x40_wl750_fv2.1_ma3_bn1_mn630_noise_prop_coeff.fits")
        n_modes = reconstructed_modes_number(path)
        self.assertEqual(n_modes, 630)
        self.assertEqual(n_modes, extract_propagation_coefficients(path).size)
        # Orders 1..34 hold 629 modes, so mode 630 belongs to order 35
        self.assertEqual(radial_order_from_n_modes(n_modes), 35)


# ---------------------------------------------------------------------------
# total_variance
# ---------------------------------------------------------------------------

class TestTotalVariance(unittest.TestCase):
    """total_variance sums the real parts of the four error contributions."""

    def test_integer_sum(self):
        self.assertAlmostEqual(total_variance(1, 2, 3, 4), 10.0, places=12)

    def test_float_sum(self):
        self.assertAlmostEqual(total_variance(0.1, 0.2, 0.3, 0.4), 1.0, places=12)

    def test_imaginary_parts_are_discarded(self):
        # The function must take np.real() of each term before summing
        result = total_variance(1 + 5j, 2 + 3j, 3 + 1j, 4 + 2j)
        self.assertAlmostEqual(result, 10.0, places=12)

    def test_all_zero(self):
        self.assertAlmostEqual(total_variance(0, 0, 0, 0), 0.0, places=12)


# ---------------------------------------------------------------------------
# build_integrator_controller_polynomials
# ---------------------------------------------------------------------------

class TestBuildIntegratorControllerPolynomials(unittest.TestCase):
    """
    build_integrator_controller_polynomials builds the integral controller
    C = g*Z/(Z-1) in polynomial form.
    """

    def test_numerator_polynomial_coefficients(self):
        # Numerator of g*Z/(Z-1) is g*Z: polynomial coefficients [g, 0]
        gain = 0.5
        num_int, _ = build_integrator_controller_polynomials(gain)
        np.testing.assert_array_almost_equal(np.real(num_int), [gain, 0.0], decimal=12)

    def test_denominator_polynomial_coefficients(self):
        # Denominator of g*Z/(Z-1) is (Z-1): polynomial coefficients [1, -1]
        _, den_int = build_integrator_controller_polynomials(1.0)
        np.testing.assert_array_almost_equal(np.real(den_int), [1.0, -1.0], decimal=12)

    def test_numerator_scales_with_gain(self):
        # Doubling the gain doubles the leading numerator coefficient
        num_int_1, _ = build_integrator_controller_polynomials(1.0)
        num_int_2, _ = build_integrator_controller_polynomials(2.0)
        self.assertAlmostEqual(
            np.real(num_int_2[0]) / np.real(num_int_1[0]), 2.0, places=12
        )


# ---------------------------------------------------------------------------
# transfer_funct
# ---------------------------------------------------------------------------

class TestTransferFunct(unittest.TestCase):
    """transfer_funct evaluates H_r and H_n from Eqs. (4)-(5) of Agapito & Pinna (2019).

    With integral control (C = g*Z/(Z-1)) and trivial W, R, M polynomials ([1]):
      - At DC (Z=1): H_n = 1  (noise fully propagated)
      - At DC (Z=1): H_r = 0  (perfect rejection via integral action)
    """

    @staticmethod
    def _dc_inputs(gain=0.5):
        """Return polynomial arrays evaluated at DC (omega=0)."""
        plant_num = np.array([1.0])   # n1*n2*n3 = 1
        plant_den = funct_d2(1)        # d1*d2*d3 = delay polynomial
        omega_dc = np.array([0.0])
        num_int, den_int = build_integrator_controller_polynomials(gain)
        Z = np.exp(1j * omega_dc * 0.001)
        return plant_num, num_int, plant_den, den_int, Z

    def test_H_n_equals_one_at_DC(self):
        # Integral control has unity DC gain on the noise path
        plant_num, num_int, plant_den, den_int, Z = self._dc_inputs(gain=0.5)
        _, H_n = transfer_funct(plant_num, num_int, plant_den, den_int, Z)
        self.assertAlmostEqual(abs(H_n[0]), 1.0, places=6)

    def test_H_r_equals_zero_at_DC(self):
        # Integral control perfectly rejects a DC disturbance
        plant_num, num_int, plant_den, den_int, Z = self._dc_inputs(gain=0.5)
        H_r, _ = transfer_funct(plant_num, num_int, plant_den, den_int, Z)
        self.assertAlmostEqual(abs(H_r[0]), 0.0, places=6)

    def test_output_length_matches_frequency_vector(self):
        n_freq = 50
        omega = np.linspace(0.01, 100.0, n_freq)
        num_int, den_int = build_integrator_controller_polynomials(0.3)
        Z = np.exp(1j * omega * 0.001)
        plant_num = np.array([1.0])
        plant_den = funct_d2(1)
        H_r, _ = transfer_funct(plant_num, num_int, plant_den, den_int, Z)
        self.assertEqual(len(H_r), n_freq)


# ---------------------------------------------------------------------------
# interpolate_vector
# ---------------------------------------------------------------------------

class TestInterpolateVector(unittest.TestCase):
    """interpolate_vector: linear interpolation, zeros outside the original range."""

    def test_identity_on_same_grid(self):
        x = np.linspace(0, 1, 10)
        y = x ** 2
        np.testing.assert_array_almost_equal(interpolate_vector(x, x, y), y, decimal=12)

    def test_out_of_range_returns_zero(self):
        x_orig = np.array([1.0, 2.0, 3.0])
        y_orig = np.array([1.0, 4.0, 9.0])
        x_new  = np.array([0.0, 4.0])   # both outside [1, 3]
        np.testing.assert_array_equal(interpolate_vector(x_new, x_orig, y_orig), [0.0, 0.0])

    def test_midpoint_interpolation(self):
        x_orig = np.array([0.0, 1.0])
        y_orig = np.array([0.0, 10.0])
        result = interpolate_vector(np.array([0.5]), x_orig, y_orig)
        self.assertAlmostEqual(result[0], 5.0, places=12)


# ---------------------------------------------------------------------------
# compute_noise_PSD
# ---------------------------------------------------------------------------

class TestComputeNoisePSD(unittest.TestCase):
    """compute_noise_PSD builds a flat (white) noise PSD for each mode."""

    def test_flat_value_equals_variance_over_bandwidth(self):
        omega     = np.linspace(1.0, 10.0, 200)
        bandwidth = 10.0 - 1.0
        sigma2_w  = np.array([1.0, 4.0])
        PSD_w     = compute_noise_PSD_intermediate(omega, 2, sigma2_w)
        for i, s2 in enumerate(sigma2_w):
            np.testing.assert_array_almost_equal(
                PSD_w[i, :], np.full(200, s2 / bandwidth)
            )

    def test_output_shape(self):
        omega    = np.linspace(1.0, 10.0, 50)
        PSD_w    = compute_noise_PSD_intermediate(omega, 3, np.ones(3))
        self.assertEqual(PSD_w.shape, (3, 50))

    def test_integral_recovers_variance(self):
        # ∫ PSD_w dω over the bandwidth must equal sigma2_w
        omega    = np.linspace(1.0, 10.0, 100001)
        sigma2_w = np.array([3.0])
        PSD_w    = compute_noise_PSD_intermediate(omega, 1, sigma2_w)
        recovered = scipy_integrate.simpson(PSD_w[0, :], omega)
        self.assertAlmostEqual(recovered, sigma2_w[0], places=4)


# ---------------------------------------------------------------------------
# flux_for_frame_for_pixel
# ---------------------------------------------------------------------------

class TestFluxForFrameForPixel(unittest.TestCase):
    """flux_for_frame_for_pixel computes the photon count per pixel per frame."""

    @staticmethod
    def _formula(flux, D, fr, mag, n_sub):
        sub_side = D / n_sub
        sub_area = sub_side ** 2
        return (flux / fr) * sub_area * 10 ** (-mag / 2.5) / 4

    def test_matches_analytical_formula(self):
        cases = [
            (9e12, 38.5, 1000, 7,  100, 1000),
            (1e10,  8.0,  500, 10,  40,  500),
        ]
        for flux, D, fr, mag, n_sub, area in cases:
            with self.subTest(mag=mag):
                self.assertAlmostEqual(
                    flux_for_frame_for_pixel(flux, D, fr, mag, n_sub),
                    self._formula(flux, D, fr, mag, n_sub),
                    places=10,
                )

    def test_brighter_star_gives_higher_flux(self):
        kw = dict(photon_flux=9e12, telescope_diameter=38.5, frame_rate=1000,
                  n_subaperture=100)
        self.assertGreater(
            flux_for_frame_for_pixel(**kw, magnitudo=5),
            flux_for_frame_for_pixel(**kw, magnitudo=10),
        )

    def test_result_is_positive(self):
        self.assertGreater(
            flux_for_frame_for_pixel(9e12, 38.5, 1000, 7, 100), 0
        )

    def test_can_return_all_flux_components(self):
        flux = 9e12
        D = 38.5
        fr = 1000
        mag = 7
        n_sub = 100
        n_pix = 4

        components = flux_for_frame_for_pixel(
            flux,
            D,
            fr,
            mag,
            n_sub,
            pixels_per_subaperture=n_pix,
            return_components=True,
        )

        sub_side = D / n_sub
        sub_area = sub_side ** 2
        scale = 10 ** (-mag / 2.5)
        expected_total = (flux / fr) * (n_sub ** 2) * sub_area * scale
        expected_sub = (flux / fr) * sub_area * scale
        expected_pix = expected_sub / n_pix

        self.assertAlmostEqual(components["flux_total_per_frame"], expected_total, places=10)
        self.assertAlmostEqual(components["flux_per_subaperture_per_frame"], expected_sub, places=10)
        self.assertAlmostEqual(components["flux_per_pixel_per_frame"], expected_pix, places=10)

    def test_total_flux_consistent_with_subaperture_partition(self):
        params = dict(
            photon_flux=9e12,
            telescope_diameter=38.5,
            frame_rate=1000,
            magnitudo=7,
            n_subaperture=100,
            return_components=True,
        )

        components = flux_for_frame_for_pixel(**params)
        reconstructed_total = components["flux_per_subaperture_per_frame"] * (params["n_subaperture"] ** 2)
        self.assertAlmostEqual(components["flux_total_per_frame"], reconstructed_total, places=10)


# ---------------------------------------------------------------------------
# compute_slope_noise_variance
# ---------------------------------------------------------------------------

class TestComputeSlopeNoiseVariance(unittest.TestCase):
    """compute_slope_noise_variance computes sigma^2_slope  [Eqs. 12, 14]."""

    def test_pure_photon_noise_case(self):
        # With sky=dark=RON=0 and F=1:
        #   pixel_variance = n_phot
        #   slope_var = sum(x_i^2 * n_phot) / (4*n_phot)^2 = sum(x_i^2) / (16*n_phot)
        pixel_pos = np.array([1.0, 0.0, 0.0, 0.0])
        n_phot = flux_for_frame_for_pixel(9e12, 38.5, 1000, 7, 100)
        expected = np.sum(pixel_pos ** 2) / n_phot    
        result = compute_slope_noise_variance(
            1.0, pixel_pos, 0, 0, 0, 9e12, 38.5, 1000, 7, 100
        )
        self.assertAlmostEqual(result, expected, places=10)

    def test_result_is_positive(self):
        result = compute_slope_noise_variance(
            1.0, [1, 0, 0, 0], 0, 0, 5, 9e12, 38.5, 1000, 7, 100
        )
        self.assertGreater(result, 0)


# ---------------------------------------------------------------------------
# aliasing and optical gain
# ---------------------------------------------------------------------------

class TestAliasingDefaultsAndOpticalGain(unittest.TestCase):
    """Regression tests for aliasing defaults and optical-gain broadcasting."""
   
    @staticmethod
    def _formula(omega, alpha, sigma_slope, c, D, v, N):
        w0      = 2 * np.pi * (N + 1) * v / D
        om_min  = np.min(omega)
        om_max  = np.max(omega)
        integral = (
            w0 ** alpha * (w0 - om_min)
            + (om_max ** (alpha + 1) - w0 ** (alpha + 1)) / (alpha + 1)
        )
        
        return ((sigma_slope) ** 2) / (c ** 2 * integral)
    

    @patch("src.Functions.k_coeff_aliasing", return_value=np.array([1.0]))
    def test_psd_final_alias_defaults_alpha_to_minus_17_over_3(self, mock_k):
        omega = np.array([1.0, 2.0, 4.0])

        PSD_final_alias(
            c_optg=2.0,
            actuators_number=1,
            omega_temp_freq_interval=omega,
            telescope_diameter=8.0,
            seeing=0.8,
            modulation_radius=3.0,
            windspeed=10.0,
            maximum_radial_order_corrected=5,
            file_path_matrix_R="dummy.fits",
        )

        self.assertEqual(mock_k.call_args.kwargs["alpha"], DEFAULT_ALIASING_ALPHA)

    @patch("src.Functions.k_coeff_aliasing", return_value=np.array([1.0, 4.0]))
    def test_psd_final_alias_accepts_row_vector_optical_gain(self, mock_k):
        omega = np.array([1.0, 2.0, 4.0])
        c_optg = np.array([[2.0, 4.0, 8.0, 16.0]])

        result = PSD_final_alias(
            c_optg=c_optg,
            actuators_number=2,
            omega_temp_freq_interval=omega,
            telescope_diameter=8.0,
            seeing=0.8,
            modulation_radius=3.0,
            windspeed=10.0,
            maximum_radial_order_corrected=5,
            file_path_matrix_R="dummy.fits",
            alpha=-1.0,
        )

        expected = aliasing_psd_from_coeffs(
            2,
            omega,
            np.array([1.0, 4.0]),
            alpha=-1.0,
            telescope_diameter=8.0,
            windspeed=10.0,
            maximum_radial_order_corrected=5,
        ) / np.array([[2.0], [4.0]]) ** 2

        np.testing.assert_allclose(result, expected)
        mock_k.assert_called_once()

    def test_matches_analytical_formula(self):
        omega = np.logspace(0, 3, 500)   # 1 … 1000 rad/s
        alpha, sigma, c = -17 / 3, 0.01, 0.8
        D, v, N = 38.5, 8.0, 88
        expected = self._formula(omega, alpha, sigma, c, D, v, N)
        self.assertAlmostEqual(
            compute_k_prime(omega, sigma, D, v, N, alpha=alpha) / c**2,
            expected,
            places=10,
        )

    def test_result_is_positive(self):
        omega = np.logspace(0, 3, 200)
        self.assertGreater(
            compute_k_prime(omega, 0.01, 38.5, 8.0, 88, alpha=-17 / 3),
            0,
        )

    @patch("src.Functions._load_optical_gain_grid")
    def test_compute_optical_gain_accepts_generic_paired_grid(self, mock_load_grid):
        mock_load_grid.return_value = (
            np.array(
                [
                    [
                        [1.0, 2.0],
                        [3.0, 4.0],
                    ],
                    [
                        [5.0, 6.0],
                        [7.0, 8.0],
                    ],
                ]
            ),
            np.array([0.5, 1.0]),
            np.array([0.0, 4.0]),
        )

        result = compute_optical_gain(
            "system_mod0.fits",
            "system_mod4.fits",
            seeing=0.75,
            modulation_radius=2.0,
            actuators_number=2,
        )

        expected = np.array([[4.0], [5.0]])
        np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------------
# Tests that require files already present in the repository
# ---------------------------------------------------------------------------

class TestOpticalGainModulationAxisFromFiles(unittest.TestCase):
    """Modulation radii are inferred from the file names (_mod0 / _mod3)."""

    def test_soul_mod3_at_grid_node_returns_mod3_table(self):
        from astropy.io import fits

        file_mod0 = os.path.join(REPO_ROOT, "src/file_fits/LBT/SOUL_og_mod0_bn2.fits")
        file_mod3 = os.path.join(REPO_ROOT, "src/file_fits/LBT/SOUL_og_mod3_bn2.fits")
        with fits.open(file_mod3) as hdul:
            gain_mod3 = hdul[0].data
            seeing_vals = hdul[1].data

        # At modulation 3 and a seeing grid node the interpolation must
        # return the mod3 table itself, with no contribution from mod0.
        result = compute_optical_gain(
            file_mod0, file_mod3,
            seeing=float(seeing_vals[2]), modulation_radius=3.0,
            actuators_number=gain_mod3.shape[1],
        )
        np.testing.assert_allclose(result[:, 0], gain_mod3[2], rtol=1e-6)


class TestOpticalGainModeScaling(unittest.TestCase):
    """k(seeing, n) rescaling of the OGs when fewer modes than the table are corrected."""

    def setUp(self):
        # OG paths in the YAML are relative to the repository root.
        self._cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        self.addCleanup(os.chdir, self._cwd)
        params = load_parameters(
            os.path.join(REPO_ROOT, "params_Total_variance_SOUL_LUCI2.yaml"))
        self.cfgs = params["binning_configs"]

    def k(self, n, seeing=0.8, cur=1, cfgs=None):
        return optical_gain_mode_scaling(
            self.cfgs if cfgs is None else cfgs, cur, n, seeing, 3.0)

    def test_full_table_returns_one(self):
        self.assertEqual(self.k(630), 1.0)
        self.assertEqual(self.k(700), 1.0)

    def test_at_node_matches_independent_fits_ratio(self):
        from astropy.io import fits

        base = os.path.join(REPO_ROOT, "src/file_fits/LBT")
        with fits.open(os.path.join(base, "SOUL_og_mod3_ext630.fits")) as h:
            og1 = np.asarray(h[0].data)[2]   # row 2 = seeing 0.8"
            self.assertAlmostEqual(float(h[1].data[2]), 0.8)
        with fits.open(os.path.join(base, "SOUL_og_mod3_bn2.fits")) as h:
            og2 = np.asarray(h[0].data)[2]
            self.assertAlmostEqual(float(h[1].data[2]), 0.8)
        # Common modes across nodes = smallest table (bin4, 54 modes).
        expected = np.mean(og2[:54] / og1[:54])
        self.assertAlmostEqual(self.k(209, 0.8), expected, delta=1e-6 * expected)

    def test_linear_between_nodes(self):
        mid = self.k(419.5)
        self.assertAlmostEqual(mid, 0.5 * (self.k(209) + 1.0), places=10)

    def test_monotonic_and_in_unit_interval(self):
        ns = [30, 54, 70, 90, 150, 209, 400, 630]
        for seeing in (0.6, 1.0):
            ks = [self.k(n, seeing) for n in ns]
            self.assertTrue(all(0.0 < v <= 1.0 for v in ks), ks)
            self.assertTrue(all(b >= a for a, b in zip(ks, ks[1:])), ks)

    def test_constant_below_smallest_node(self):
        self.assertAlmostEqual(self.k(30), self.k(54), places=12)

    def test_seeing_clamped_to_table_range(self):
        self.assertAlmostEqual(self.k(209, 2.0), self.k(209, 1.4), places=12)
        self.assertAlmostEqual(self.k(209, 0.2), self.k(209, 0.4), places=12)

    def test_k_decreases_with_seeing(self):
        k06, k10, k14 = (self.k(209, s) for s in (0.6, 1.0, 1.4))
        self.assertGreater(k06, k10)
        self.assertGreater(k10, k14)

    def test_no_smaller_tables_returns_one(self):
        only1 = {1: self.cfgs[1]}
        self.assertEqual(self.k(300, cfgs=only1), 1.0)


class TestLoadParameters(unittest.TestCase):
    """load_parameters reads the YAML configuration file."""

    def setUp(self):
        self.yaml_path = os.path.join(REPO_ROOT, "params_ANDES.yaml")

    def test_returns_dict(self):
        self.assertIsInstance(load_parameters(self.yaml_path), dict)

    def test_expected_top_level_keys_present(self):
        params = load_parameters(self.yaml_path)
        for key in ("telescope", "atmosphere", "wavefront_sensor",
                    "data", "frequency_ranges", "control"):
            self.assertIn(key, params)

    def test_telescope_diameter_value(self):
        params = load_parameters(self.yaml_path)
        self.assertAlmostEqual(params["telescope"]["telescope_diam"], 38.5)

    def test_number_of_actuators(self):
        params = load_parameters(self.yaml_path)
        self.assertIsInstance(params["control"]["n_modes"], int)


class _ChdirMixin:
    """Mixin that changes cwd to REPO_ROOT before each test and restores it after."""

    def setUp(self):
        self._orig_dir = os.getcwd()
        os.chdir(REPO_ROOT)

    def tearDown(self):
        os.chdir(self._orig_dir)


class TestBuildOpticalGainGrid(_ChdirMixin, unittest.TestCase):
    """_load_gain_grid assembles a 2×N array from ANDES FITS files."""

    def test_output_is_3d_ndarray(self):
        file_mod0 = "src/file_fits/ANDES/ANDES_og_mod0.fits"
        file_mod4 = "src/file_fits/ANDES/ANDES_og_mod4.fits"
        grid, _, _ = _load_gain_grid(file_mod0, file_mod4)
        self.assertIsInstance(grid, np.ndarray)
        self.assertEqual(grid.ndim, 3)

    def test_two_rows_one_per_modulation_radius(self):
        # One row for mod0, one for mod4
        file_mod0 = "src/file_fits/ANDES/ANDES_og_mod0.fits"
        file_mod4 = "src/file_fits/ANDES/ANDES_og_mod4.fits"
        grid, _, _ = _load_gain_grid(file_mod0, file_mod4)
        self.assertEqual(grid.shape[0], 2)

    def test_all_values_are_positive(self):
        file_mod0 = "src/file_fits/ANDES/ANDES_og_mod0.fits"
        file_mod4 = "src/file_fits/ANDES/ANDES_og_mod4.fits"
        grid, _, _ = _load_gain_grid(file_mod0, file_mod4)
        self.assertTrue(np.all(grid > 0))


class TestReadSigmaSlopes(_ChdirMixin, unittest.TestCase):
    """read_sigma_slopes reads slope RMS data from FITS."""

    FILE = "src/file_fits/ANDES/slopes_std_time_avg_all.fits"

    def test_returns_ndarray_and_axes(self):
        """Verifies that the function returns three ndarrays (data, seeing_axis, mod_radius_axis)."""
        data, seeing_vals, modal_radius_vals = read_sigma_slopes(self.FILE)
        self.assertIsInstance(data, np.ndarray)
        self.assertIsInstance(seeing_vals, np.ndarray)
        self.assertIsInstance(modal_radius_vals, np.ndarray)

    def test_non_negative_values(self):
        """Verifies that the extracted slope RMS data contains only non-negative values."""
        data, _, _ = read_sigma_slopes(self.FILE)
        self.assertTrue(np.all(data >= 0))


class TestLoadPSDWindshake(_ChdirMixin, unittest.TestCase):
    """load_PSD_windshake reads the windshake tip/tilt PSD from a FITS file."""

    FILE = "src/file_fits/ANDES/morfeo_windshake8ms_psd_2022_1k.fits"

    def test_returns_two_arrays(self):
        freq, psd = load_PSD_windshake(self.FILE)
        self.assertIsNotNone(freq)
        self.assertIsNotNone(psd)

    def test_frequencies_are_positive(self):
        freq, _ = load_PSD_windshake(self.FILE)
        self.assertTrue(np.all(freq > 0))

    def test_psd_has_two_modes_tip_and_tilt(self):
        freq, psd = load_PSD_windshake(self.FILE)
        self.assertEqual(psd.shape[0], 2)

    def test_psd_and_frequency_lengths_match(self):
        freq, psd = load_PSD_windshake(self.FILE)
        self.assertEqual(psd.shape[1], len(freq))

# ---------------------------------------------------------------------------
# turbulence_psd
# ---------------------------------------------------------------------------

class TestTurbulencePSD(unittest.TestCase):
    """Test the atmospheric turbulence PSD computation."""

    def test_missing_n_modes_raises_type_error(self):
        """Verifies that omitting the mandatory n_modes argument fails fast."""
        with self.assertRaises(TypeError):
            # Calling without n_modes must raise a TypeError immediately
            turbulence_psd(
                0.0, 0.0, 4.0, [0.0, 0.0, 0.0], 0.15, 25.0, 0.0, 
                15.0, 0.0, np.array([1.0]), np.array([1.0])
            )

    def test_integral_over_omega_matches_tilt_spatial_variance(self):
        """The PSD integrated over omega must give the spatial tilt variance.

        Expected value: arte von Karman spatial covariance of Z2 (r0=0.15 m,
        L0=25 m, D=8.222 m), independent of the temporal model.
        """
        from arte.atmo.von_karman_covariance_calculator import \
            VonKarmanSpatioTemporalCovariance
        from arte.atmo.cn2_profile import Cn2Profile
        from arte.types.guide_source import GuideSource
        from arte.types.aperture import CircularOpticalAperture

        r0, L0, D, v = 0.15, 25.0, 8.222, 10.0
        space_freqs = np.logspace(-4, 4, 100)
        freqs_hz = np.logspace(-3, np.log10(500.0), 1000)
        psd = turbulence_psd(0.0, 0.0, D / 2, [0.0, 0.0, 0.0], r0, L0, 0.0,
                             v, 0.0, space_freqs, freqs_hz, n_modes=1)
        var_nm2 = scipy_integrate.simpson(psd[0], x=2 * np.pi * freqs_hz)

        vk = VonKarmanSpatioTemporalCovariance(
            source1=GuideSource((0, 0), np.inf), source2=GuideSource((0, 0), np.inf),
            aperture1=CircularOpticalAperture(D / 2, [0, 0, 0]),
            aperture2=CircularOpticalAperture(D / 2, [0, 0, 0]),
            cn2_profile=Cn2Profile.from_r0s([r0], [L0], [0.0], [v], [0.0]),
            spat_freqs=space_freqs)
        cov = np.real(np.squeeze(vk.getZernikeCovariance(2, 2)))
        cov_rad2 = float(getattr(cov, 'value', cov))
        expected_nm2 = cov_rad2 * (500.0 / (2 * np.pi)) ** 2

        np.testing.assert_allclose(var_nm2, expected_nm2, rtol=0.02)


# ---------------------------------------------------------------------------
# find_best_gain
# ---------------------------------------------------------------------------

class TestFindBestGain(unittest.TestCase):
    """Tests the modal block optimization sweep logic."""

    @patch('src.Functions._compute_modal_variance_grid')
    def test_returns_three_elements_and_respects_arrays(
        self, mock_modal_grid
    ):
        """
        Verifies that find_best_gain returns (best_gain, gain_values, variances)
        and aggregates modal variances correctly.
        """
        # 1. Mock the precomputed modal variance grid used by find_best_gain.
        # Two modes, three gains. Summed variance is minimal at gain 0.2.
        gain_values = np.array([0.1, 0.2, 0.3])
        modal_variances = np.array([
            [10.4, 10.0, 10.2],
            [5.3, 5.0, 5.4],
        ])
        mock_modal_grid.return_value = (gain_values, modal_variances)

        # 2. Call the function with dummy structural inputs
        best_gain, gains, variances = find_best_gain(
            gain_min=0.1,
            gain_max=0.4, 
            omega_temp_freq_interval=np.array([1.0]),
            t_0=0.001,
            plant_num=np.array([1.0]),
            plant_den=np.array([1.0]), 
            telescope_diameter=8.0,
            fried_parameter=0.15,
            excess_noise_factor=1.0,
            sky_background=0.0,
            dark_current=0.0, 
            readout_noise=0.0,
            photon_flux=1000,
            frame_rate=1000, 
            magnitude=0.0,
            n_subaperture=40,
            slope_computer_weights=np.array([1.0]),
            fitting_coeff=0.27, 
            alpha=-17/3,
            seeing=0.8,
            modulation_radius=3.0,
            wind_speed=15.0,
            maximum_radial_order_corrected=10, 
            reconstruction_matrix_path="dummy.fits",
            psd_turbulence=MagicMock(),
            psd_windshake=MagicMock(), 
            sigma_slopes_path="dummy.fits",
            c_optg=np.array([1.0]),
            actuators_number=2,
            modes_to_optimize=[0, 1]
        )
        
        # 3. Assertions
        self.assertIsInstance(gains, np.ndarray)
        self.assertIsInstance(variances, np.ndarray)
        self.assertEqual(len(gains), len(variances))
        np.testing.assert_allclose(gains, gain_values)
        np.testing.assert_allclose(variances, np.sum(modal_variances, axis=0))
        
        # Check if the minimum is found at gain = 0.2
        self.assertAlmostEqual(best_gain, 0.2, places=2)


# ---------------------------------------------------------------------------
# Aliasing PSD normalization (compute_k_prime + aliasing_psd_from_coeffs)
# ---------------------------------------------------------------------------

class TestAliasingPSDNormalization(unittest.TestCase):
    """
    The aliasing PSD is flat up to the knee omega_0 = 2*pi*(N+1)*V/D and then
    falls as omega^alpha. Whatever the position of the knee, its integral over
    the band must equal sigma_slope^2 * p_i.
    """

    D = 8.0
    SIGMA_SLOPE = 0.7
    P_COEFF = np.array([2.0, 0.5])
    OMEGA_MIN = 2 * np.pi * 1e-3
    OMEGA_MAX = 2 * np.pi * 50.0

    def _psd(self, windspeed, max_order, n_points=20001):
        w0 = omega_0(self.D, windspeed, max_order)
        omega = np.linspace(self.OMEGA_MIN, self.OMEGA_MAX, n_points)
        if w0 < self.OMEGA_MAX:
            # Put a node on the slope discontinuity to keep the quadrature accurate
            omega = np.union1d(omega, [w0])
        k_prime = compute_k_prime(omega, self.SIGMA_SLOPE, self.D, windspeed, max_order)
        psd = aliasing_psd_from_coeffs(self.P_COEFF.size, omega, self.P_COEFF * k_prime,
                                       self.D, windspeed, max_order)
        return omega, psd

    def _assert_variance(self, omega, psd):
        integral = scipy_integrate.trapezoid(psd, omega, axis=-1)
        np.testing.assert_allclose(integral, self.SIGMA_SLOPE ** 2 * self.P_COEFF,
                                   rtol=1e-6)

    def test_integral_equals_variance_with_knee_inside_band(self):
        windspeed, max_order = 8.0, 20
        self.assertLess(omega_0(self.D, windspeed, max_order), self.OMEGA_MAX)

        omega, psd = self._psd(windspeed, max_order)

        self._assert_variance(omega, psd)
        self.assertTrue(np.all(psd > 0.0))
        self.assertLess(psd[0, -1], psd[0, 0])

    def test_psd_is_flat_and_positive_with_knee_above_band(self):
        max_order = 35
        # From just above the band edge to far above it
        for windspeed in (12.0, 25.0, 100.0):
            with self.subTest(windspeed=windspeed):
                self.assertGreater(omega_0(self.D, windspeed, max_order), self.OMEGA_MAX)

                omega, psd = self._psd(windspeed, max_order)

                flat_level = (self.SIGMA_SLOPE ** 2 * self.P_COEFF
                              / (self.OMEGA_MAX - self.OMEGA_MIN))
                self.assertTrue(np.all(psd > 0.0))
                np.testing.assert_allclose(psd, flat_level[:, None] * np.ones_like(psd),
                                           rtol=1e-10)
                self._assert_variance(omega, psd)

    def test_flat_level_is_continuous_across_band_edge(self):
        max_order = 35
        omega = np.array([self.OMEGA_MIN, self.OMEGA_MAX])
        levels = []
        for ratio in (1 - 1e-6, 1 + 1e-6):
            windspeed = ratio * self.OMEGA_MAX * self.D / (2 * np.pi * (max_order + 1))
            w0 = omega_0(self.D, windspeed, max_order)
            k_prime = compute_k_prime(omega, self.SIGMA_SLOPE, self.D, windspeed, max_order)
            levels.append(k_prime * w0 ** DEFAULT_ALIASING_ALPHA)

        np.testing.assert_allclose(levels[0], levels[1], rtol=1e-5)
