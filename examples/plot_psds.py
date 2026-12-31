#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt

from src.Functions import (
    DEFAULT_ALIASING_ALPHA,
    load_parameters,
    seeing_to_r0,
    turbulence_psd,
    temporal_variance,
    aliasing_variance,
    measure_variance,
    build_transfer_function,
    compute_optical_gain,
    funct_d2,
    radial_order_from_n_modes,
    reconstructed_modes_number,
)
from src.config_utils import resolve_binning_config


def plot_system_psds(mode_index=0, plot_inputs=False, show_plot=True,
                     gain_value=None, n_modes=None, disable_aliasing=False,
                     plot_transfer_functions=True):
    print(f"\nGenerating PSD plot for Mode {mode_index}...")

    # 1. Load parameters
    #param = load_parameters('params_ANDES.yaml')
    param = load_parameters('params_SOUL.yaml')
    # SOUL defines n_modes, matrices and OG files per binning
    param = resolve_binning_config(param)

    if n_modes is not None:
        n_actuators = n_modes
    else:
        n_actuators = param['control']['n_modes']
    D = param['telescope']['telescope_diam']
    aperture_radius = D / 2.0
    aperture_center = [0, 0, 0]

    L0 = param['atmosphere']['outer_scale']
    wind_speed = param['atmosphere']['wind_speed']
    seeing = param['atmosphere']['seeing']
    r0 = seeing_to_r0(seeing)
    layers_altitude = 0.0
    wind_direction = 0.0

    plant = param['plant']
    plant_num = np.asarray(plant['numerator'])
    plant_den_base = np.asarray(plant['denominator'])

    F_excess_noise = param['wavefront_sensor']['value_for_F_excess_noise']
    sky_background = param['wavefront_sensor']['sky_backgr']
    dark_current = param['wavefront_sensor']['dark_curr']
    readout_noise = param['wavefront_sensor']['noise_readout']

    file_path_R1 = param['data']['reconstruction_matrix']
    file_mod0 = param['data']['optical_gain_models'][0]
    file_mod4 = param['data']['optical_gain_models'][1]
    sigma_slopes_path = param['data']['sigma_slopes']

    t_0 = param['control']['sampling_time']
    frame_rate = 1.0 / t_0
    temporal_freqs = np.logspace(param['frequency_ranges']['temporal_freqs_min'],
                                 np.log10(frame_rate / 2.0),
                                 param['frequency_ranges']['temporal_freqs_n'])
    omega = 2 * np.pi * temporal_freqs

    spatial_freqs = np.logspace(-4, 4, 100)

    T_tot = plant['total_delay']
    modulation_radius = param['wavefront_sensor']['modulation_radius']
    maximum_radial_order = radial_order_from_n_modes(reconstructed_modes_number(file_path_R1))
    alpha_ = DEFAULT_ALIASING_ALPHA

    phot_flux = float(param['guide_star']['flux_photons'])
    magnitude = param['guide_star']['magn']
    n_subapert = param['wavefront_sensor']['number_of_sub']
    x_pixel = param['control']['slope_computer_weights']

    if gain_value is not None:
        print(f"Using user-provided gain value: {gain_value}")
        gain_array = np.full(n_actuators, float(gain_value))
    else:
        gain_value = param['control'].get('gain_value')
        if gain_value is not None:
            gain_array = np.full(n_actuators, float(np.asarray(gain_value).ravel()[0]))
        else:
            gain_array = np.full(n_actuators, float(param['control']['gain_min']))

    # 2. Generate Atmospheric Input
    PSD_atmosf = turbulence_psd(0, 0, aperture_radius, aperture_center,
                                r0, L0, layers_altitude,
                                wind_speed, wind_direction,
                                spatial_freqs, temporal_freqs,
                                n_modes=n_actuators)
    PSD_vibration_zeros = np.zeros_like(PSD_atmosf)

    # 3. Build Transfer Functions
    plant_den = np.polymul(plant_den_base, funct_d2(T_tot))
    H_r, H_n = build_transfer_function(
        omega,
        t_0,
        n_actuators,
        plant_num,
        plant_den,
        gain=gain_array,
    )

    # 4. Compute Optical Gain (needed for aliasing)
    c_optg = compute_optical_gain(file_mod0=file_mod0,
                                  file_mod1=file_mod4,
                                  seeing=seeing,
                                  modulation_radius=modulation_radius,
                                  actuators_number=n_actuators)

    # 5. Extract PSDs from separate functions
    _, _, PSD_out_temp, PSD_in_temp = temporal_variance(
        PSD_atmosf, PSD_vibration_zeros, H_r, n_actuators, omega
    )

    if not disable_aliasing:
        _, _, PSD_out_alias, PSD_in_alias = aliasing_variance(
            transf_funct=H_n,
        actuators_number=n_actuators,
        omega_temp_freq_interval=omega,
        c_optg=c_optg,
        alpha=alpha_,
        telescope_diameter=D,
        seeing=seeing,
        modulation_radius=modulation_radius,
        windspeed=wind_speed,
        maximum_radial_order_corrected=maximum_radial_order,
        file_path_matrix_R=file_path_R1,
        file_path_sigma_slopes=sigma_slopes_path
        )

    _, _, PSD_out_meas, PSD_in_meas = measure_variance(
        F_excess=F_excess_noise,
        pixel_pos=x_pixel,
        sky_bkg=sky_background,
        dark_curr=dark_current,
        read_out_noise=readout_noise,
        photon_flux=phot_flux,
        telescope_diameter=D,
        frame_rate=frame_rate,
        magnitudo=magnitude,
        n_subaperture=n_subapert,
        file_path_matrix_R=file_path_R1,
        omega_temp_freq_interval=omega,
        transf_funct=H_n,
        actuators_number=n_actuators,
        c_optg=c_optg
    )

    if mode_index < 0 or mode_index >= n_actuators:
        raise ValueError(f"mode_index must be between 0 and {n_actuators - 1}")

    # The library returns nm^2/(rad/s); here the frequency axis is in Hz, so convert to nm^2/Hz.
    PSD_in_temp = 2 * np.pi * np.real(PSD_in_temp)
    PSD_in_alias = 2 * np.pi * np.real(PSD_in_alias) if not disable_aliasing else 0
    PSD_in_meas = 2 * np.pi * np.real(PSD_in_meas)
    PSD_out_temp = 2 * np.pi * np.real(PSD_out_temp)
    PSD_out_alias = 2 * np.pi * np.real(PSD_out_alias) if not disable_aliasing else 0
    PSD_out_meas = 2 * np.pi * np.real(PSD_out_meas)

    # Variance calculation
    var_temp_in = integrate.simpson(PSD_in_temp[mode_index, :], temporal_freqs)
    var_alias_in = integrate.simpson(PSD_in_alias[mode_index, :], temporal_freqs) if not disable_aliasing else 0
    var_meas_in = integrate.simpson(PSD_in_meas[mode_index, :], temporal_freqs)
    var_temp_out = integrate.simpson(PSD_out_temp[mode_index, :], temporal_freqs)
    var_alias_out = integrate.simpson(PSD_out_alias[mode_index, :], temporal_freqs) if not disable_aliasing else 0
    var_meas_out = integrate.simpson(PSD_out_meas[mode_index, :], temporal_freqs)

    # Print RMS (square root of variance) for debug
    print(f"Turbulence RMS (Input):    {np.sqrt(var_temp_in):.2e} nm")
    print(f"Aliasing RMS (Input):      {np.sqrt(var_alias_in):.2e} nm") if not disable_aliasing else None
    print(f"Noise RMS (Input):         {np.sqrt(var_meas_in):.2e} nm")
    print(f"Turbulence RMS (Output):   {np.sqrt(var_temp_out):.2e} nm")
    print(f"Aliasing RMS (Output):     {np.sqrt(var_alias_out):.2e} nm") if not disable_aliasing else None
    print(f"Noise RMS (Output):        {np.sqrt(var_meas_out):.2e} nm")

    # 6. Create Plot
    plt.figure(figsize=(12, 7))
    freqs = temporal_freqs

    if plot_inputs:
        plt.loglog(freqs, PSD_in_temp[mode_index, :], label='Turbulence (Open Loop)',
                   color='tab:blue', linestyle='--', alpha=0.6)
        if not disable_aliasing:
            plt.loglog(freqs, PSD_in_alias[mode_index, :], label='Aliasing (Open Loop)',
                       color='tab:orange', linestyle='--', alpha=0.6)
        plt.loglog(freqs, PSD_in_meas[mode_index, :], label='Noise (Open Loop)',
                   color='tab:green', linestyle='--', alpha=0.6)

    plt.loglog(freqs, PSD_out_temp[mode_index, :], label='Turbulence Residual (Servo-lag)',
               color='tab:blue', linewidth=2.5)
    if not disable_aliasing:
        plt.loglog(freqs, PSD_out_alias[mode_index, :], label='Aliasing Residual',
                   color='tab:orange', linewidth=2.5)
    plt.loglog(freqs, PSD_out_meas[mode_index, :], label='Noise Residual',
               color='tab:green', linewidth=2.5)

    psd_total = (PSD_out_temp[mode_index, :] +
                 (PSD_out_alias[mode_index, :] if not disable_aliasing else 0) +
                 PSD_out_meas[mode_index, :])

    plt.loglog(freqs, psd_total, label='Total PSD (Sum)',
               color='black', linewidth=3, linestyle='-.')

    plt.xlim(0.1, freqs[-1])
    plt.title(f"Spectral Analysis (PSD) in Closed Loop - Zernike Mode {mode_index}"
              f"\nLoop Gain = {gain_array[0]:.2f}", fontsize=14)
    plt.xlabel("Temporal Frequency [Hz]", fontsize=12)
    plt.ylabel("Power Spectral Density [nm² / Hz]", fontsize=12)
    plt.grid(True, which="both", linestyle=":", alpha=0.7)
    plt.legend(loc='lower left', fontsize=11)

    plt.tight_layout()

    # 7. Transfer function magnitudes (same quantity that multiplies the input PSDs)
    if plot_transfer_functions:
        plt.figure(figsize=(12, 7))
        plt.loglog(freqs, np.abs(H_r[mode_index, :]) ** 2,
                   label='|H_r|² (rejection)', color='tab:blue', linewidth=2.5)
        plt.loglog(freqs, np.abs(H_n[mode_index, :]) ** 2,
                   label='|H_n|² (noise)', color='tab:green', linewidth=2.5)
        plt.axhline(1.0, color='gray', linestyle=':', linewidth=1)
        plt.xlim(0.1, freqs[-1])
        plt.ylim(1e-7, 1e2)
        plt.title(f"Closed-Loop Transfer Functions - Zernike Mode {mode_index}"
                  f"\nLoop Gain = {gain_array[mode_index]:.2f}", fontsize=14)
        plt.xlabel("Temporal Frequency [Hz]", fontsize=12)
        plt.ylabel("Squared Magnitude", fontsize=12)
        plt.grid(True, which="both", linestyle=":", alpha=0.7)
        plt.legend(loc='lower right', fontsize=11)
        plt.tight_layout()

    if show_plot:
        plt.show()
    else:
        plt.close('all')

    return {
        "mode_index": int(mode_index),
        "frequencies": freqs,
        "psd_total": psd_total,
        "var_temp_in": float(var_temp_in),
        "var_alias_in": float(var_alias_in) if not disable_aliasing else 0,
        "var_meas_in": float(var_meas_in),
        "var_temp_out": float(var_temp_out),
        "var_alias_out": float(var_alias_out) if not disable_aliasing else 0,
        "var_meas_out": float(var_meas_out),
    }


if __name__ == "__main__":
    plot_system_psds(mode_index=0, plot_inputs=True, gain_value=0.2,
                     n_modes=10, disable_aliasing=False,
                     plot_transfer_functions=False)
