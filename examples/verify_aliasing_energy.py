#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from scipy import integrate
from astropy.io import fits
import matplotlib.pyplot as plt

from src.Functions import (
    DEFAULT_ALIASING_ALPHA,
    PSD_final_alias,
    compute_optical_gain,
    load_parameters,
    read_sigma_slopes,
    double_interpolation_sigma_slope,
    extract_propagation_coefficients,
    radial_order_from_n_modes,
    reconstructed_modes_number,
)

display = False  # Set to False to disable detailed printout of results

def verify_aliasing_energy():
    print("\n" + "="*80)
    print(" VERIFY ALIASING ENERGY CONSERVATION")
    print(" (Variance from Slopes vs PSD Integral SA vs PSD Integral PASSATA)")
    print("="*80 + "\n")

    # 1. Load Parameters
    param = load_parameters('params_ANDES.yaml')
    D = param['telescope']['telescope_diam']
    seeing = param['atmosphere']['seeing']
    modulation_radius = param['wavefront_sensor']['modulation_radius']
    alpha = DEFAULT_ALIASING_ALPHA
    n_actuators = param['control']['n_modes']
    wind_speed = param['atmosphere']['wind_speed']

    file_mod0 = param['data']['optical_gain_models'][0]
    file_mod4 = param['data']['optical_gain_models'][1]
    file_reconstructor = param['data']['reconstruction_matrix']
    file_sigma_slopes = param['data']['sigma_slopes']
    max_rad_ord = radial_order_from_n_modes(reconstructed_modes_number(file_reconstructor))

    t_0 = param['control']['sampling_time']
    temporal_freqs = np.logspace(-3, np.log10(1.0 / (2.0 * t_0)), 1000)
    omega_sa = 2 * np.pi * temporal_freqs

    # 2. Compute Optical Gain
    c_optg = compute_optical_gain(
        file_mod0,
        file_mod4,
        seeing,
        modulation_radius,
        actuators_number=n_actuators,
    )

    # --------------------------------------------------------------------------------
    # METHOD 1: Direct target variance
    # ---------------------------------------------------------------------------
    data_slopes, seeing_vals, modal_radius_vals = read_sigma_slopes(file_sigma_slopes)

    sigma_slope_alias = double_interpolation_sigma_slope(
        modal_radius_vals, seeing_vals, data_slopes,
        modulation_radius, seeing
    )

    p_coeff = np.asarray(extract_propagation_coefficients(file_reconstructor), dtype=float).ravel()
    n_modes = min(n_actuators, p_coeff.size, c_optg.shape[0])
    p_coeff = p_coeff[:n_modes]
    c_optg_modes = np.squeeze(c_optg[:n_modes])

    var_from_slopes = sigma_slope_alias ** 2 * p_coeff / (c_optg_modes ** 2)

    # --------------------------------------------------------------------------------
    # METHOD 2: Numerical integral of SA PSD
    # --------------------------------------------------------------------------------
    psd_sa = PSD_final_alias(
        c_optg=c_optg,
        actuators_number=n_modes,
        omega_temp_freq_interval=omega_sa,
        alpha=alpha,
        telescope_diameter=D,
        seeing=seeing,
        modulation_radius=modulation_radius,
        windspeed=wind_speed,
        maximum_radial_order_corrected=max_rad_ord,
        file_path_matrix_R=file_reconstructor,
        file_path_sigma_slopes=file_sigma_slopes,
    )
    var_from_psd = integrate.simpson(psd_sa, omega_sa, axis=-1)

    # --------------------------------------------------------------------------------
    # METHOD 3: Integral of empirical PASSATA PSD
    # --------------------------------------------------------------------------------
    file_psd_passata = "src/file_fits/ANDES/modal_psd_aliasing.fits"
    try:
        with fits.open(file_psd_passata) as hdul:
            data_passata = hdul[0].data # pylint: disable=no-member

        # Column 0: frequency in Hz; other columns: modal PSDs in nm^2/Hz, without optical gain.
        freq_passata = data_passata[:, 0]
        psd_passata = data_passata[:, 1:n_modes + 1].T
        var_passata = integrate.simpson(psd_passata, freq_passata, axis=-1)
        var_passata = var_passata / c_optg_modes[:var_passata.size] ** 2
        passata_available = True
    except FileNotFoundError:
        print(f"[!] File {file_psd_passata} not found. Skipping End-to-End comparison.")
        passata_available = False

    # --------------------------------------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------------------------------------
    n_modes_report = min(len(var_from_slopes), len(var_from_psd))
    if passata_available:
        n_modes_report = min(n_modes_report, len(var_passata))

    if display:
        n_modes = len(var_from_slopes)
        x = np.arange(1, n_modes + 1)+1
        plt.figure(figsize=(10, 6))
        plt.plot(x, var_from_slopes, label='Variance from Slopes (SA)', marker='o')
        plt.plot(x, var_from_psd, label='Variance from PSD Integral (SA)', marker='x')
        if passata_available:
            plt.plot(x[:len(var_passata)], var_passata, label='Variance from PSD Integral (PASSATA)', marker='s')
        plt.xscale('log')
        plt.yscale('log')
        plt.xlabel('Mode Index')
        plt.ylabel('Variance')
        plt.title('Aliasing Variance Comparison')
        plt.legend()
        plt.grid(True, which="both", ls="--")
        plt.tight_layout()
        plt.show()

    print(f"shape var_from_psd: {var_from_psd.shape}, shape omega_sa: {omega_sa.shape}")
    print(f"{'Mode':<6} | {'Var from Slopes (SA)':<22} | {'Var PSD Integral (SA)':<22}"
          f" | {'Var PASSATA Integral':<22}")
    print("-" * 80)

    for i in range(min(10, n_modes_report)):
        pass_val = f"{var_passata[i]:.4e}" if passata_available else "N/A"
        print(f"{i:<6} | {var_from_slopes[i]:<22.4e} | {var_from_psd[i]:<22.4e} | {pass_val:<22}")

    print("-" * 80)
    sum_slopes = float(np.sum(var_from_slopes))
    sum_psd = float(np.sum(var_from_psd))
    sum_passata = f"{np.sum(var_passata):.4e}" if passata_available else "N/A"
    print(f"{'TOTAL':<6} | {sum_slopes:<22.4e} | {sum_psd:<22.4e}"
          f" | {sum_passata:<22}\n")

    return {
        "n_modes": int(n_modes),
        "var_from_slopes_total": sum_slopes,
        "var_from_psd_total": sum_psd,
        "passata_available": bool(passata_available),
        "var_passata_total": float(np.sum(var_passata)) if passata_available else None,
    }


if __name__ == "__main__":
    verify_aliasing_energy()
