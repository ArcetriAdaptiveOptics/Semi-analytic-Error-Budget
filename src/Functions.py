#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 12 15:43:33 2025

@author: greta
"""
# pylint: disable=C

import yaml
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import re
from scipy import integrate
from astropy.io import fits                                                    
import sympy as sp                                                             
from scipy.interpolate import RegularGridInterpolator                        

from arte.types.guide_source import GuideSource 
from arte.types.aperture import CircularOpticalAperture 
from arte.atmo.von_karman_covariance_calculator import VonKarmanSpatioTemporalCovariance 
from arte.atmo.cn2_profile import Cn2Profile                                                                                     


DEFAULT_SIGMA_SLOPES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    'src',
    'file_fits',
    'ANDES',
    'slopes_std_time_avg_all.fits' 
)
DEFAULT_ALIASING_ALPHA = - 17 / 3


# Reads the YAML file (where parameters are listed) and returns a dictionary.

def load_parameters(yaml_file,verbose=False):
    
    with open(yaml_file, 'r', encoding='utf-8') as stream:                     
                                                                               
        try: 
            
            parameters = yaml.safe_load(stream)
            if verbose:
                print("Parameters loaded successfully.")
            return parameters
        
        except yaml.YAMLError as exc:
            raise ValueError("Error in parameters YAML file") from exc
     
        except FileNotFoundError as exc:
            raise FileNotFoundError from exc


# Function to compute r0 from seeing

def seeing_to_r0(seeing, wavelength=500e-9):
    """
    Converts atmospheric seeing (in arcseconds) to Fried parameter r0 (in meters).
    """
    
    seeing_rad = np.deg2rad(seeing / 3600.0)
    r0 = 0.9759 * wavelength / seeing_rad
    return r0


def radial_order_from_n_modes(n_modes):
    """
    Radial order of the last corrected mode, with modes starting from tip.

    Piston is not among the modes, so orders 1..n contain N = n(n+3)/2 modes.
    The order of mode N is the smallest n that contains it:

        n = ceil((-3 + sqrt(9 + 8 N)) / 2)

    Parameters
    ----------
    n_modes : int
        Number of corrected modes (tip is the first one).

    Returns
    -------
    int
        Radial order (1 for tip/tilt).
    """
    n_modes = int(n_modes)

    if n_modes < 1:
        raise ValueError("n_modes must be >= 1")

    return int(np.ceil((-3 + np.sqrt(9 + 8 * n_modes)) / 2))


# Function to define the d2 array, whose length depends on the value of T_total.

def funct_d2(T_total):

    d2 = np.zeros(T_total + 1)
    d2[0] = 1
    
    return d2
    

# Function that returns the numerator and denominator of the integrator controller C = g*Z/(Z-1)
# expressed as polynomials in Z (descending powers, np.polyval convention).
# Note: Formerly named funct_C, renamed to build_integrator_controller_polynomials for clarity.

def build_integrator_controller_polynomials(gain):

    Z_symbolic = sp.symbols('Z')
    C = (Z_symbolic * gain) / (Z_symbolic - 1)

    num, den = sp.fraction(C)

    num_int = np.array(sp.Poly(num, Z_symbolic).all_coeffs(), dtype=complex)
    den_int = np.array(sp.Poly(den, Z_symbolic).all_coeffs(), dtype=complex)

    return num_int, den_int
  
  
# Function to compute the numerator and denominator polynomials of the transfer functions H_r and H_n
# using np.polymul, np.polyadd and polyval (to evaluate them at Z).
# The expressions written below were derived from Equations (4) and (5) (in "Semianalytical error budget 
# for adaptive optics systems with pyramid wavefront sensors", Agapito and Pinna, 2019).
# The plant (WFS * Reconstructor+Delay * DM) is represented by its pre-multiplied polynomials
# plant_num and plant_den.  The controller for a single mode is controller_num / controller_den.

def transfer_funct(plant_num, controller_num, plant_den, controller_den, Z):
    """Evaluate both H_r and H_n for a single mode.

    Parameters
    ----------
    plant_num : array_like
        Pre-multiplied plant numerator polynomial (np.polyval convention).
    controller_num : array_like
        Controller numerator polynomial for this mode.
    plant_den : array_like
        Pre-multiplied plant denominator polynomial.
    controller_den : array_like
        Controller denominator polynomial for this mode.
    Z : array_like
        Complex frequency vector.
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(H_r, H_n)`` evaluated over ``Z``.
    """
    H_r_coeff_num = np.polymul(plant_den, controller_den)
    H_r_coeff_den = np.polyadd(
        np.polymul(plant_den, controller_den),
        np.polymul(plant_num, controller_num),
    )
    H_n_coeff_num = np.polymul(plant_num, controller_num)
    H_n_coeff_den = H_r_coeff_den

    H_r_num = np.polyval(H_r_coeff_num, Z)
    H_r_den = np.polyval(H_r_coeff_den, Z)
    H_n_num = np.polyval(H_n_coeff_num, Z)
    H_n_den = np.polyval(H_n_coeff_den, Z)

    H_r = H_r_num / H_r_den
    H_n = H_n_num / H_n_den

    return H_r, H_n
        
        
# Function to compute the controller (num_int, den_int) polynomial arrays for all modes using an integrator.

def compute_int_coeff(gain, actuators_number=1):

    num_int_example, den_int_example = build_integrator_controller_polynomials(gain[0])

    num_int_array = np.zeros((actuators_number, len(num_int_example)), dtype=complex)
    den_int_array = np.zeros((actuators_number, len(den_int_example)), dtype=complex)

    for i in range(actuators_number):
        num_int_array[i, :], den_int_array[i, :] = build_integrator_controller_polynomials(gain[i])

    if actuators_number == 1:
        num_int_array = num_int_array[0]
        den_int_array = den_int_array[0]

    return num_int_array, den_int_array
  

# Function to compute both transfer functions H_r and H_n for all modes.

def compute_H(actuators_number, omega_temp_freq_interval, plant_num, controller_num_matrix, plant_den, controller_den_matrix, Z):

    H_r = np.zeros((actuators_number, len(omega_temp_freq_interval)), dtype=complex)
    H_n = np.zeros((actuators_number, len(omega_temp_freq_interval)), dtype=complex)

    for i in range(actuators_number):
        H_r[i, :], H_n[i, :] = transfer_funct(
            plant_num,
            controller_num_matrix[i, :],
            plant_den,
            controller_den_matrix[i, :],
            Z,
        )

    return H_r, H_n


def _as_controller_coefficient_matrix(coefficients, actuators_number, coefficient_name):

    coefficients = np.asarray(coefficients, dtype=complex)

    if coefficients.ndim == 1:
        if coefficients.size == 0:
            raise ValueError(f"{coefficient_name} must not be empty")
        return np.tile(coefficients[np.newaxis, :], (actuators_number, 1))

    if coefficients.ndim == 2:
        if coefficients.shape[1] == 0:
            raise ValueError(f"{coefficient_name} must not be empty")

        if coefficients.shape[0] == 1 and actuators_number > 1:
            return np.repeat(coefficients, actuators_number, axis=0)

        if coefficients.shape[0] != actuators_number:
            raise ValueError(
                f"{coefficient_name} must have shape (N_coeff,) or (N_modes, N_coeff); "
                f"received {coefficients.shape} for N_modes={actuators_number}"
            )

        return coefficients

    raise ValueError(f"{coefficient_name} must be a 1D or 2D array")


def build_transfer_function_from_controller_polynomials(controller_num, controller_den,
                                                        omega_temp_freq_interval, t_0,
                                                        actuators_number, plant_num, plant_den):
    """
    Build the closed-loop transfer function using explicit controller polynomials.

    Parameters
    ----------
    controller_num : array_like
        Controller numerator polynomial (descending powers of Z).
        Shape ``(N_coeff,)`` (broadcast to all modes) or ``(N_modes, N_coeff)``.
        An integrator C(Z) = g Z / (Z-1) → ``[g, 0]``.
    controller_den : array_like
        Controller denominator polynomial.  Same shape rules as above.
    omega_temp_freq_interval : array_like
        Angular temporal frequency vector [rad s⁻¹].
    t_0 : float
        Sampling period [s].
    actuators_number : int
        Number of modes / actuators.
    plant_num : array_like
        Pre-multiplied plant numerator polynomial (e.g. ``n1 * n2 * n3``).
    plant_den : array_like
        Pre-multiplied plant denominator polynomial (e.g. ``d1 * d2 * d3``).
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(H_r, H_n)`` matrices of shape ``(N_modes, N_freq)``.
    """
    controller_num_matrix = _as_controller_coefficient_matrix(
        controller_num, actuators_number, "controller_num"
    )
    controller_den_matrix = _as_controller_coefficient_matrix(
        controller_den, actuators_number, "controller_den"
    )

    if np.any(np.isclose(controller_den_matrix[:, 0], 0.0)):
        raise ValueError("The leading controller denominator coefficient must be non-zero")

    Z = np.exp(1j * np.asarray(omega_temp_freq_interval) * t_0)

    return compute_H(
        actuators_number,
        omega_temp_freq_interval,
        plant_num,
        controller_num_matrix,
        plant_den,
        controller_den_matrix,
        Z,
    )


# Function to compute the transfer function H.
# The plant is given as pre-multiplied polynomials plant_num and plant_den.
# The controller is either an integrator (pass gain=) or explicit IIR polynomials
# (pass controller_num= and controller_den=).

def build_transfer_function(omega_temp_freq_interval, t_0, actuators_number,
                            plant_num, plant_den,
                            *, gain=None, controller_num=None, controller_den=None):
    """Build both closed-loop transfer functions H_r and H_n.

    Parameters
    ----------
    omega_temp_freq_interval : array_like
        Angular temporal frequency vector [rad s⁻¹].
    t_0 : float
        Sampling period [s].
    actuators_number : int
        Number of modes / actuators.
    plant_num : array_like
        Pre-multiplied plant numerator polynomial (e.g. ``n1 * n2 * n3``).
    plant_den : array_like
        Pre-multiplied plant denominator polynomial (e.g. ``d1 * d2 * d3``).
    gain : array_like, optional
        Per-mode integrator gain vector.  Mutually exclusive with
        ``controller_num``/``controller_den``.
    controller_num : array_like, optional
        Explicit controller numerator (descending powers of Z).
    controller_den : array_like, optional
        Explicit controller denominator (descending powers of Z).
    """
    if gain is not None and gain.shape != (actuators_number,):
        raise ValueError(f"gain must have shape ({actuators_number},), got {gain.shape}")
    if controller_num is not None:
        if controller_num.ndim != 2:
            raise ValueError("controller_num must be a 2D array")
        if controller_num.shape[0] != actuators_number:
            raise ValueError(
                f"controller_num must have shape (N_modes, N_coeff), got {controller_num.shape} for N_modes={actuators_number}"
            )
    if controller_den is not None:
        if controller_den.ndim != 2:
            raise ValueError("controller_den must be a 2D array")
        if controller_den.shape[0] != actuators_number:
            raise ValueError(
                f"controller_den must have shape (N_modes, N_coeff), got {controller_den.shape} for N_modes={actuators_number}"
            )
    
    if gain is not None:
        ctrl_num, ctrl_den = compute_int_coeff(gain, actuators_number)
    elif controller_num is not None and controller_den is not None:
        ctrl_num = controller_num
        ctrl_den = controller_den
    else:
        raise ValueError(
            "Provide either 'gain' (integrator) or both "
            "'controller_num' and 'controller_den'"
        )

    return build_transfer_function_from_controller_polynomials(
        ctrl_num,
        ctrl_den,
        omega_temp_freq_interval,
        t_0,
        actuators_number,
        plant_num,
        plant_den,
    )
    

# single mode version of the transfer function builder, for convenience when only one mode is considered (e.g. tip-tilt).

def build_transfer_function_single_mode(omega_temp_freq_interval, t_0,
                            plant_num, plant_den, gain=None,
                            controller_num=None, controller_den=None):
    """Build both closed-loop transfer functions H_r and H_n.
       Single-mode version of the more general build_transfer_function,
       for convenience when only one mode is considered (e.g. tip-tilt).
    
    Parameters
    ----------
    omega_temp_freq_interval : array_like
        Angular temporal frequency vector [rad s⁻¹].
    t_0 : float
        Sampling period [s].
    plant_num : array_like
        Pre-multiplied plant numerator polynomial (e.g. ``n1 * n2 * n3``).
    plant_den : array_like
        Pre-multiplied plant denominator polynomial (e.g. ``d1 * d2 * d3``).
    gain : array_like, optional
        Scalar gain.  Mutually exclusive with
        ``controller_num``/``controller_den``.
    controller_num : array_like, optional
        Explicit controller numerator (descending powers of Z).
        1D array of shape (N_num_coeff,).
    controller_den : array_like, optional
        Explicit controller denominator (descending powers of Z).
        1D array of shape (N_den_coeff,).
    """
    gain = np.atleast_1d(gain) if gain is not None else None
    if gain is not None and gain.shape != (1,):
        raise ValueError(f"gain must have shape (1,), got {gain.shape}")
    if controller_num is not None and controller_num.ndim != 1:
        raise ValueError("controller_num must be a 1D array")
    if controller_den is not None and controller_den.ndim != 1:
        raise ValueError("controller_den must be a 1D array")

    if gain is not None:
        ctrl_num, ctrl_den = compute_int_coeff(gain)
    elif controller_num is not None and controller_den is not None:
        ctrl_num = controller_num
        ctrl_den = controller_den
    else:
        raise ValueError(
            "Provide either 'gain' (integrator) or both "
            "'controller_num' and 'controller_den'"
        )
    
    H_r, H_n = build_transfer_function_from_controller_polynomials(
        ctrl_num,
        ctrl_den,
        omega_temp_freq_interval,
        t_0,
        1,
        plant_num,
        plant_den,
    )
    
    return H_r, H_n
    

# Function to obtain the atmospheric PSD for n_modes Zernike modes starting from tip (j=2).
# Returns a 2D array of shape (n_modes, len(tempor_freqs)), in nm^2/(rad/s), sampled at
# tempor_freqs [Hz]: integrate over omega = 2*pi*f, as all the other PSDs of the budget.
# Note: n_modes is a mandatory argument to prevent silent under-calculation bugs.

def turbulence_psd(rho, theta, aperture_radius, aperture_center, r0, L0, layers_altitude,
                   wind_speed, wind_direction, space_freqs, tempor_freqs, n_modes):
    
    source = GuideSource((rho, theta), np.inf)
    aperture = CircularOpticalAperture(aperture_radius, aperture_center)
    cn2_profile = Cn2Profile.from_r0s([r0],[L0], [layers_altitude], [wind_speed], [wind_direction])

    vk = VonKarmanSpatioTemporalCovariance(
        source1=source, source2=source, aperture1=aperture, aperture2=aperture,
        cn2_profile=cn2_profile, spat_freqs=space_freqs)

    modes = list(range(2, 2 + n_modes))

    # Worker function to compute a single mode
    def compute_single_mode(m):
        psd = vk.getGeneralZernikeCPSD(j=[m], k=[m], temp_freqs=tempor_freqs)
        return np.real(psd[0, 0, :])

    PSD_atmo = []
    
    # -------------------------------------------------------------------------
    # Multiprocessing approach
    # -------------------------------------------------------------------------
    print(f" -> Parallel computation started on {os.cpu_count()} cores for {n_modes} modes...")
    
    with ThreadPoolExecutor() as executor:
        for m, result in zip(modes, executor.map(compute_single_mode, modes)):
            PSD_atmo.append(result)
            # Print progress every 500 modes to avoid console spam
            if (m - 1) % 500 == 0:
                print(f"    -> Completed {m - 1}/{n_modes} modes...")

    PSD_atmo = np.array(PSD_atmo)

    # Convert from rad^2 to nm^2
    wvl_ref = 500e-9  
    rad2_to_nm2 = (wvl_ref * 1e9 / (2 * np.pi))**2
    PSD_atmo *= rad2_to_nm2

    # arte returns a PSD per Hz (its integral over f is the variance); the budget
    # integrates over omega, so convert to a PSD per rad/s.
    PSD_atmo /= 2 * np.pi

    return PSD_atmo


# Function to calculate the Fitting Error, see Equation (7) (in "Semianalytical error budget 
# for adaptive optics systems with pyramid wavefront sensors", Agapito and Pinna, 2019).
# The analytical formula yields rad^2; the function converts it to nm^2 to match the other terms.

def fitting_variance(fitting_coeff, actuators_number, telescope_diameter, r0, wavelength=500e-9,
                     verbose=False):
    """
    Calculates the Fitting Error variance and converts it from rad^2 to nm^2.
    """
    # Variance in rad^2
    var_fitting_rad2 = fitting_coeff * actuators_number ** (-0.9) * (telescope_diameter / r0) ** (5/3)
    
    # Conversion factor from rad^2 to nm^2
    rad2_to_nm2 = (wavelength * 1e9 / (2 * np.pi)) ** 2
    
    # Variance in nm^2
    var_fitting_nm2 = var_fitting_rad2 * rad2_to_nm2
    
    if verbose:
        print(f"Fitting variance: {var_fitting_nm2:.2f} nm^2")
        print(f"Fitting standard deviation: {np.sqrt(var_fitting_nm2):.2f} nm")

    return var_fitting_nm2


# Funtion to compute the output PSD by multiplying the squared modulus of the transfert function with the
# input PSD.
# This term appears as the integrand in Equations (8), (10), and (15) in "Semianalytical error budget 
# for adaptive optics systems with pyramid wavefront sensors", Agapito and Pinna (2019).

def func_out(function, function_input):
    
    funtion_output = (np.abs(function)) ** 2 * (function_input)   
    
    return funtion_output
    

# Function to compute the numerical integral of the output PSD over the interval of 
# the considered frequencies using Simpson's function.

def integrate_function(integrand_function, integr_interval): 
    
    result = integrate.simpson(integrand_function, integr_interval)
    
    return result


# Function that allows us to load the windshake PSD and their corresponding frequencies
      
def load_PSD_windshake(file_path_wind, target_frequencies=None): 
    """
    Loads the windshake PSD from a FITS file.
    If target_frequencies is provided, it automatically interpolates 
    and normalizes the PSD to match the target frequency grid.
    """
    with fits.open(file_path_wind) as hdul: 
        try: 
            data = hdul[0].data                                                
            frequencies = data[0, :]                                           
            PSD_windshake = data[1:, :]                                        
            
            # Conversione integrata
            PSD_windshake = PSD_windshake / (2 * np.pi)

            # Interpolazione dinamica (se richiesta)
            if target_frequencies is not None:
                if not np.array_equal(frequencies, target_frequencies):
                    # Passiamo solo le frequenze e la PSD grezza
                    PSD_windshake = interpolate_and_normalize_psd(
                        target_frequencies, frequencies, PSD_windshake
                    )
                frequencies = target_frequencies

            return frequencies, PSD_windshake

        except Exception as exc: 
            print(exc)
            return None, None
 
    
# Function to resize PSD so the number of modes matches the number of actuators

def align_psd_modes(PSD_in, actuators_number):

    PSD_in = np.asarray(PSD_in)  

    if PSD_in.ndim != 2:
        raise ValueError("PSD input must be a 2D array")

    n_modes_in, n_freq = PSD_in.shape

    PSD_out = np.zeros((actuators_number, n_freq), dtype=PSD_in.dtype)
    n_copy = min(n_modes_in, actuators_number)
    PSD_out[:n_copy, :] = PSD_in[:n_copy, :]

    return PSD_out 
 
    
# Function to resize the vibration PSD to match the size of the atmospheric turbulence PSD 
# by filling with zeros, if needed.

def resize_psd_like(PSD_atmo_turb, PSD_vibration):
    
    PSD_vib_1= np.zeros_like(PSD_atmo_turb)
    m = min(PSD_vibration.shape[0], PSD_vib_1.shape[0])
    PSD_vib_1[:m, :] = PSD_vibration[:m, :]

    return PSD_vib_1  


# Computes the output PSD by applying the corresponding transfer function to the input PSD 
# (using the function "func_out"). Than, the function integrates each modal output PSD over 
# the given frequency range, as described in Equation (8), (10) and (15) in "Semianalytical error budget 
# for adaptive optics systems with pyramid wavefront sensors", Agapito and Pinna (2019). 
# The function also allows the computation of the variance in the open loop case.

def compute_output_PSD_and_integrate(actuators_number, transf_funct, PSD_input, omega_temp_freq_interval):
    
    variance_OL = 0 
    variance_CL = 0 
    
    PSD_out = np.zeros_like(PSD_input)
    
    for i in range (actuators_number):                                  
         
        integral_OL = integrate_function(PSD_input[i, :], omega_temp_freq_interval)
        variance_OL += integral_OL
        
        PSD_out[i, :] = func_out(transf_funct[i, :], PSD_input[i, :])
        integral_CL = integrate_function(PSD_out[i, :], omega_temp_freq_interval)
        variance_CL += integral_CL
         
    return variance_OL, variance_CL, PSD_out


# Function to compute vibration variance in open loop and closed loop, returning also open loop and closed loop PSDs

def vibration_variance(PSD_vibration, transf_funct, actuators_number, omega_temp_freq_interval,
                       verbose=False):
 
    PSD_vib = align_psd_modes(PSD_vibration, actuators_number)
    PSD_input = PSD_vib
    
    variance_vibr_OL, variance_vibr_CL, PSD_output = compute_output_PSD_and_integrate (actuators_number, transf_funct, 
                                                                                       PSD_input, omega_temp_freq_interval)

    if verbose:
        print(f"Vibration variance OL: {variance_vibr_OL:.2f} nm^2")
        print(f"Vibration standard deviation OL: {np.sqrt(variance_vibr_OL):.2f} nm")
        print(f"Vibration variance CL: {variance_vibr_CL:.2f} nm^2")  
        print(f"Vibration standard deviation CL: {np.sqrt(variance_vibr_CL):.2f} nm")  
    
    return variance_vibr_OL, variance_vibr_CL, PSD_output, PSD_input 


# Computes the temporal variance by resizing the vibration PSD, summing atmospheric turbulence PSD 
# and vibration PSD, applying the transfer function, and integrating over the frequency interval.
# See Equation (8) (in "Semianalytical error budget for adaptive optics systems with pyramid wavefront sensors", 
# Agapito and Pinna, 2019)

def temporal_variance(
    PSD_atmo_turb,
    PSD_vibration,
    transf_funct,
    actuators_number,
    omega_temp_freq_interval,
    verbose=False
):

    PSD_atmo = align_psd_modes(PSD_atmo_turb, actuators_number)
    PSD_vib_aligned = align_psd_modes(PSD_vibration, actuators_number)
    PSD_vib = resize_psd_like(PSD_atmo, PSD_vib_aligned)

    PSD_input = PSD_atmo + PSD_vib

    variance_temp_OL, variance_temp_CL, PSD_output = compute_output_PSD_and_integrate(actuators_number, transf_funct, 
                                                                                      PSD_input, omega_temp_freq_interval)

    if verbose:
        print(f"Temporal variance OL: {variance_temp_OL:.2f} nm^2") 
        print(f"Temporal standard deviation OL: {np.sqrt(variance_temp_OL):.2f} nm")
        print(f"Temporal variance CL: {variance_temp_CL:.2f} nm^2") 
        print(f"Temporal standard deviation CL: {np.sqrt(variance_temp_CL):.2f} nm")
    
    return variance_temp_OL, variance_temp_CL, PSD_output, PSD_input 


# Function to extract the noise propagation coefficients from the reconstruction matrix.

def extract_propagation_coefficients(file_path_matrix_R): 
    
    with fits.open(file_path_matrix_R) as hdul: 
        
        try: 

            if len(hdul) > 1:
                h = hdul[1]
            else:
                h = hdul[0]
            R = np.array(h.data.copy())                # pylint: disable=E1101
            if R.ndim == 2:    
                return np.diag(R @ R.T)
            else:
                # If the data is already a 1D array, we assume it's the diagonal of R @ R.T
                # and return it directly
                return R

        except Exception as exc:
            
            print(exc) 
            return None


def reconstructed_modes_number(file_path_matrix_R):
    """Return the number of modes reconstructed by the reconstruction matrix.

    It can be larger than the number of corrected modes (``control.n_modes``).
    Aliasing depends on the reconstructed modes: they set the knee of its PSD.

    Parameters
    ----------
    file_path_matrix_R : str
        FITS file with the reconstruction matrix, shape (n_modes, n_slopes), or
        with the vector of noise propagation coefficients, shape (n_modes,).

    Returns
    -------
    int
        Number of reconstructed modes.
    """
    with fits.open(file_path_matrix_R) as hdul:
        # Same HDU as in extract_propagation_coefficients
        hdu = hdul[1] if len(hdul) > 1 else hdul[0]
        return int(hdu.shape[0])


# =============================================================================
# OPTICAL GAIN MODULE
# =============================================================================

# Function to build the optical gain grid from FITS files.
# It reads the modal optical gain values for two modulation radii and arranges them 
# into a 2D grid indexed by modulation radius and seeing.

def _load_gain_grid(file_mod1, file_mod2):
    """
    Loads and stacks the ANDES optical gain data from two separate FITS files.
    It returns:
    - A 2D grid of gain values indexed by modulation radius and seeing.
    - The seeing axis values.
    - The modulation radius axis values.
    """
    
    modal_radius_vals = np.zeros(2)

    with fits.open(file_mod1) as hdul:
        gain_mod0 = hdul[0].data
        seeing_vals = hdul[1].data
        modal_radius_vals[0] = 0  # Assuming the first file corresponds to modulation radius = 0
        
    with fits.open(file_mod2) as hdul:
        gain_mod4 = hdul[0].data
        seeing_vals_check = hdul[1].data
        modal_radius_vals[1] = 4  # Assuming the second file corresponds to modulation radius = 4

    # Check for consistency: the seeing axes in the two FITS files must match
    if not np.array_equal(seeing_vals, seeing_vals_check):
        raise ValueError("Consistency error: the seeing axes in the two FITS files do not match.")

    # Return both the stacked grid and the seeing axis
    return np.stack([gain_mod0, gain_mod4], axis=0), seeing_vals, modal_radius_vals

# Function to compute the modal optical gain for a given modulation radius and seeing.
# Uses an optical gain grid from ANDES_og_mod0.fits and ANDES_og_mod4.fits and performs
# a 2D interpolation to estimate the modal gain for the given modulation radius and seeing

def _format_modal_optical_gain(c_optg, actuators_number, gain_name="c_optg"):
    """Normalize optical gain to a column vector of shape ``(N_modes, 1)``."""
    gain_array = np.real_if_close(np.asarray(c_optg), tol=1000)

    if np.iscomplexobj(gain_array):
        gain_array = np.real(gain_array)

    if gain_array.size == 0:
        raise ValueError(f"{gain_name} must not be empty")

    gain_vector = np.asarray(gain_array, dtype=float).reshape(-1)

    if gain_vector.size == 1:
        gain_vector = np.full(actuators_number, gain_vector.item(), dtype=float)
    elif gain_vector.size < actuators_number:
        raise ValueError(
            f"{gain_name} contains only {gain_vector.size} values, "
            f"but {actuators_number} modes are required"
        )
    else:
        gain_vector = gain_vector[:actuators_number]

    if np.any(np.isclose(gain_vector, 0.0)):
        raise ValueError(f"{gain_name} must be non-zero for all requested modes")

    return gain_vector[:, np.newaxis]


def _infer_modulation_radius_from_filename(file_path):
    """Infer a modulation radius from file names like ``*_mod4.fits``."""
    match = re.search(r'mod([0-9]+(?:\.[0-9]+)?)', os.path.basename(str(file_path)))

    if match is None:
        return None

    return float(match.group(1))


def _resolve_modulation_radius_axis(file_mod_low, file_mod_high, modulation_radii=None):
    """Resolve the 2-point modulation-radius axis for paired FITS optical-gain grids."""
    if modulation_radii is not None:
        modal_radius_vals = np.asarray(modulation_radii, dtype=float).reshape(-1)

        if modal_radius_vals.size != 2:
            raise ValueError("modulation_radii must contain exactly two values")

        return modal_radius_vals

    inferred_radii = [
        _infer_modulation_radius_from_filename(file_mod_low),
        _infer_modulation_radius_from_filename(file_mod_high),
    ]

    if any(radius is None for radius in inferred_radii):
        raise ValueError(
            "Unable to infer modulation radii from file names; "
            "provide modulation_radii explicitly"
        )

    return np.asarray(inferred_radii, dtype=float)


def _load_optical_gain_grid(file_mod_low, file_mod_high, modulation_radii=None):
    """Load a paired optical-gain grid with axes (modulation radius, seeing)."""
    modal_radius_vals = _resolve_modulation_radius_axis(
        file_mod_low,
        file_mod_high,
        modulation_radii=modulation_radii,
    )

    with fits.open(file_mod_low) as hdul:
        gain_mod_low = hdul[0].data
        seeing_vals = hdul[1].data

    with fits.open(file_mod_high) as hdul:
        gain_mod_high = hdul[0].data
        seeing_vals_check = hdul[1].data

    if not np.array_equal(seeing_vals, seeing_vals_check):
        raise ValueError("Consistency error: the seeing axes in the two FITS files do not match.")

    return np.stack([gain_mod_low, gain_mod_high], axis=0), seeing_vals, modal_radius_vals


# Function to compute the modal optical gain for a given modulation radius and seeing.
# Uses an optical gain grid from two fits files containing optical gain values for two different modal radii
# and performs a 2D interpolation to estimate the modal gain for the given modulation radius and seeing.

def compute_optical_gain(file_mod0, file_mod1,
                         seeing, modulation_radius,
                         actuators_number=None, modulation_radii=None):
    """
    Computes the optical gain for any system represented by two 2D FITS grids.

    The FITS inputs must contain modal optical-gain values sampled on a common
    seeing axis, with one file per modulation radius.

    If ``actuators_number`` is provided, returns a modal column vector with
    shape ``(N_modes, 1)``. Otherwise, returns a representative scalar optical
    gain averaged over the available modes.
    """
    gain_grid, seeing_vals, modal_radius_vals = _load_optical_gain_grid(
        file_mod0,
        file_mod1,
        modulation_radii=modulation_radii,
    )


    interp_optical_gain = RegularGridInterpolator((modal_radius_vals, seeing_vals),
                                                  gain_grid, bounds_error=False,
                                                  fill_value=None)

    # interpolation point
    point = np.array([[modulation_radius, seeing]])
    interpolated_gain = np.asarray(interp_optical_gain(point), dtype=float)


    if actuators_number is None:
        return float(np.mean(interpolated_gain))

    return _format_modal_optical_gain(interpolated_gain, actuators_number)


def optical_gain_mode_scaling(binning_configs, current_bin, n_modes, seeing,
                              modulation_radius):
    """
    Scalar k(seeing, n) that rescales the optical gains when fewer modes are
    corrected than in the OG table of the current binning:
    OG_i(seeing, n) = k(seeing, n) * OG_i(seeing).

    Fewer corrected modes leave a larger residual, which lowers the optical
    gains. The other binning configurations provide OG tables computed with
    fewer corrected modes; at each of them (node n_b < n_ref)

        k(seeing, n_b) = mean_i [ OG_i,b(seeing) / OG_i,ref(seeing) ],

    averaged over the modes common to all nodes, and k(seeing, n_ref) = 1.
    Between nodes k is linear in n; below the smallest node it is constant.
    Seeing is clamped to the table range. Note: the coarser binnings also
    differ in WFS sampling, which the ratio includes.

    Parameters
    ----------
    binning_configs : dict
        ``binning_configs`` section of the YAML (each entry with
        ``optical_gain_models``).
    current_bin : int
        Binning of the run (``control.bin``).
    n_modes : int
        Number of corrected modes of the run.
    seeing : float
        Seeing [arcsec].
    modulation_radius : float
        Pyramid modulation radius [lambda/D].

    Returns
    -------
    float
        k in (0, 1]; 1 when ``n_modes`` is not lower than the OG table size.
    """
    def table(cfg):
        file_low, file_high = cfg['optical_gain_models']
        grid, seeing_vals, _ = _load_optical_gain_grid(file_low, file_high)
        return file_low, file_high, grid.shape[-1], seeing_vals

    ref_cfg = binning_configs.get(current_bin, binning_configs.get(str(current_bin)))
    ref_low, ref_high, n_ref, seeing_vals = table(ref_cfg)

    if n_modes >= n_ref:
        return 1.0

    seeing_c = float(np.clip(seeing, np.min(seeing_vals), np.max(seeing_vals)))
    og_ref = compute_optical_gain(ref_low, ref_high, seeing_c, modulation_radius,
                                  actuators_number=n_ref)[:, 0]

    nodes = []
    for cfg in binning_configs.values():
        file_low, file_high, n_b, _ = table(cfg)
        if n_b < n_ref:
            og_b = compute_optical_gain(file_low, file_high, seeing_c, modulation_radius,
                                        actuators_number=n_b)[:, 0]
            nodes.append((n_b, og_b))

    if not nodes:
        print(f"WARNING: no OG table with fewer than {n_ref} modes, "
              "optical gains not rescaled for the corrected modes.")
        return 1.0

    n_common = min(n_b for n_b, _ in nodes)
    nodes.sort(key=lambda node: node[0])
    n_nodes = [n_b for n_b, _ in nodes] + [n_ref]
    k_nodes = [float(np.mean(og_b[:n_common] / og_ref[:n_common])) for _, og_b in nodes] + [1.0]

    return float(np.interp(n_modes, n_nodes, k_nodes))

# =============================================================================
# COMPARISON FOR OPTG SOUL (another way to calculate optg for the SOUL case)
# =============================================================================

# SOUL optical gain data is stored in a single FITS file as a 3D data cube,
# with axes for modulated modes, binning, and magnitudes.

def _load_soul_gain_cube(file_soul_optical_gain_cube):
    """
    Loads the SOUL optical gain data cube and its axes from a single FITS file.
    """
    with fits.open(file_soul_optical_gain_cube) as hdul:
        magnitudes = hdul[1].data     # Shape: (11,)               # pylint: disable=E1101 
        binning = hdul[2].data        # Shape: (4,)                # pylint: disable=E1101 
        mod_modes = hdul[3].data      # Shape: (6,)                # pylint: disable=E1101 
        gain_cube = hdul[4].data      # Shape: (6, 4, 11)          # pylint: disable=E1101 
    
    return mod_modes, binning, magnitudes, gain_cube

 
# SOUL optical gain is computed by performing a 2D interpolation over binning and magnitudes.

def compute_soul_optical_gain(file_soul_optical_gain_cube, 
                              target_binning, target_magnitude):
    """
    Computes the optical gain for the SOUL system using 3D interpolation.
    Axes order must match the data cube shape: (mod_modes, binning, magnitudes).
    """
    mod_modes, binning, magnitudes, gain_cube = _load_soul_gain_cube(file_soul_optical_gain_cube)
    
    n_modes = len(mod_modes)
    interpolated_gain = np.zeros(n_modes)

    for i in range(n_modes):

        interp = RegularGridInterpolator((binning, magnitudes), 
                                         gain_cube[i, :, :], 
                                         bounds_error=False, 
                                         fill_value=None)

        point = np.array([target_binning, target_magnitude])
        interpolated_gain[i] = interp(point)[0]
    
    #print("SOUL INTERPOLATED OPTICAL GAIN:",interpolated_gain)
    #print("SOUL INTERPOLATED OPTICAL GAIN SHAPE:",interpolated_gain.shape)
    
    return interpolated_gain, mod_modes

    
# Function to interpolate the resulting optical gain values from the original modal values, 
# over the target modal values (defined by the number of actuators) and reshape the resulting
# interp_gain_final to match the PSD dimensions and avoid broadcasting issues.

def final_soul_optical_gain(file_soul_optical_gain_cube, target_binning, 
                             target_magnitude, actuators_number):
    
    interp_gain, m_modes = compute_soul_optical_gain(file_soul_optical_gain_cube, 
                                                     target_binning, target_magnitude)
    
    target_modes = np.arange(actuators_number)
    
    interp_gain_final = interpolate_vector(target_modes, m_modes, interp_gain)
    
    # Reshape of interp_gain_final
    interp_gain_final = interp_gain_final.reshape(len(interp_gain_final), 1)
    
    #print("SOUL INTERPOLATED FINAL OPTICAL GAIN version 1:",interp_gain_final)
    #print("SOUL INTERPOLATED FINAL OPTICAL GAIN SHAPE version 1:",interp_gain_final.shape)
    
    return interp_gain_final


# Function to read and return the sigma slopes data from the FITS file.

def read_sigma_slopes(file_path_sigma_slopes=None):
    """
    Reads the sigma slopes data from the FITS file.
    In the current implementation, the primary HDU contains a stacked array:
      - data[0]: Seeing array
      - data[1]: Slopes RMS time average array
      
    The modulation radius axis is not currently saved in the file, so a
    default fallback array is used. Future FITS versions can store it in HDU 1.
    """
    if file_path_sigma_slopes is None:
        file_path_sigma_slopes = DEFAULT_SIGMA_SLOPES_PATH
    
    with fits.open(file_path_sigma_slopes) as hdul:
        data = hdul[0].data  # This is the stacked array
        
        # ---------------------------------------------------------------------
        # SEEING AXIS EXTRACTION
        # ---------------------------------------------------------------------
        # Extract the seeing axis from the first slice of the stack.
        # We use data[0, 0, :] to handle the 3D broadcasting used during the stack creation.
        if data[0].ndim > 1:
            seeing_vals = data[0, 0, :]
        else:
            seeing_vals = data[0]
        
        # ---------------------------------------------------------------------
        # MODULATION RADIUS AXIS EXTRACTION
        # ---------------------------------------------------------------------
        # If a future FITS file has the modulation radii in the second extension, use it.
        if len(hdul) > 1:
            modal_radius_vals = hdul[1].data
        
        else:
            raise ValueError("Modulation radius values are not found in the FITS file. "
                             "Please ensure the FITS file contains the modulation radius axis in HDU 1.")
        
        # Sort modal_radius_vals in ascending order and reorder data accordingly
        sort_idx = np.argsort(modal_radius_vals)
        modal_radius_vals = modal_radius_vals[sort_idx]
        data = data[:, sort_idx, :]  # Reorder data along the modal_radius axis
            
        return data, seeing_vals, modal_radius_vals

# Function to perform 2D interpolation of the sigma slopes data for a given modulation
# radius and seeing.

def double_interpolation_sigma_slope(modal_radius_vals, seeing_vals, data_slopes, 
                                     modulation_radius, seeing):
       
       
    interp_sigma = RegularGridInterpolator((modal_radius_vals, seeing_vals), data_slopes[1,:,:], 
                                           bounds_error=False, fill_value=None) 
    sigma_slope_aliasing = float(interp_sigma((modulation_radius, seeing)))       
    
    return sigma_slope_aliasing


# Function to compute omega_0 (w_0)

def omega_0(telescope_diameter, windspeed, maximum_radial_order_corrected):

    omega0 = 2 * np.pi * (maximum_radial_order_corrected + 1) * windspeed/telescope_diameter
    
    return omega0


# Function to compute the preliminary aliasing coefficient k' based on sigma slope, 
# temporal frequency interval and system parameters. 

def compute_k_prime(omega_temp_freq_interval, sigma_slope_alias,
                    telescope_diameter, windspeed,
                    maximum_radial_order_corrected,
                    alpha=DEFAULT_ALIASING_ALPHA):

    w_0 = omega_0(telescope_diameter, windspeed, maximum_radial_order_corrected)
    
    omega_min = np.min(omega_temp_freq_interval) 
    omega_max = np.max(omega_temp_freq_interval) 
    # If the knee is above the band the PSD is flat over the whole band.
    w_split = min(w_0, omega_max)
    integral_result = w_0 ** alpha * (w_split - omega_min) + (omega_max ** (alpha + 1)
                                                              - w_split ** (alpha + 1)) / (alpha + 1)
    
    # We apply the square of the parallel fraction directly to the slope variance,
    # which is equivalent to applying it to k' since k' is proportional to the slope variance.
    k_prime =  (sigma_slope_alias) ** 2 / integral_result
    
    return k_prime
    
    
# Function to compute the aliasing modal coefficients k based on a given modulation
# radius and seeing.
# It uses sigma slope data from FITS files and applies 2D interpolation over 
# modulation radius and seeing.

def k_coeff_aliasing(modulation_radius, seeing, telescope_diameter,
                     omega_temp_freq_interval, file_path_matrix_R, windspeed,
                     maximum_radial_order_corrected,
                     alpha=DEFAULT_ALIASING_ALPHA, file_path_sigma_slopes=None,
                     verbose=False):
    """
    Computes the aliasing modal coefficients k based on a given modulation
    radius and seeing. Uses sigma slope data and 2D interpolation.
    """

    # Dynamically receive data and axes from the reading function
    data_slopes, seeing_vals, modal_radius_vals = read_sigma_slopes(file_path_sigma_slopes)  
    
    # The interpolator uses the newly extracted grids without "magic numbers"
    sigma_slope_alias = double_interpolation_sigma_slope(
        modal_radius_vals, seeing_vals, data_slopes, 
        modulation_radius, seeing
    )
    
    k_pr = compute_k_prime(
        omega_temp_freq_interval,
        sigma_slope_alias,
        telescope_diameter,
        windspeed,
        maximum_radial_order_corrected,
        alpha=alpha,
    )
    
    p_coefficient = extract_propagation_coefficients(file_path_matrix_R)
    
    if p_coefficient is None:                                                 
        raise RuntimeError("Propagation coefficients not loaded") 
   
    if verbose:
        print("Propagation coefficients loaded successfully.")
   
    k_coeff = p_coefficient * k_pr
    
    return k_coeff


# Function to compute the aliasing PSD matrix from the modal coefficients k.

def aliasing_psd_from_coeffs(actuators_number, omega_temp_freq_interval, k,
                             telescope_diameter, windspeed,
                             maximum_radial_order_corrected,
                             alpha=DEFAULT_ALIASING_ALPHA):

    w_0 = omega_0(telescope_diameter, windspeed, maximum_radial_order_corrected)
    
    PSDaliasing = np.zeros((actuators_number, len(omega_temp_freq_interval)))
    
    for j in range(len(omega_temp_freq_interval)): 
        
        if omega_temp_freq_interval[j] <= w_0:
            
            for i in range (actuators_number): 
                
                PSDaliasing[i, j] = k[i] * (w_0 ** alpha)  
            
        else:  
            
            for i in range (actuators_number):   
            
                PSDaliasing[i, j] = k[i] * (omega_temp_freq_interval[j] ** alpha)
    
    return PSDaliasing  


# Computes the final aliasing PSD by scaling the intermediate aliasing PSD
# with the optical gain factor (1/c_optg^2).

def PSD_final_alias(c_optg, actuators_number, omega_temp_freq_interval,
                    telescope_diameter, seeing, modulation_radius, windspeed,
                    maximum_radial_order_corrected, file_path_matrix_R,
                    alpha=DEFAULT_ALIASING_ALPHA, file_path_sigma_slopes=None):

    optical_gain = _format_modal_optical_gain(c_optg, actuators_number)

    # optical gain effects are applied in the next step, so this is an "intermediate" result
    k = k_coeff_aliasing(
        modulation_radius,
        seeing,
        telescope_diameter,
        omega_temp_freq_interval,
        file_path_matrix_R,
        windspeed,
        maximum_radial_order_corrected,
        alpha=alpha,
        file_path_sigma_slopes=file_path_sigma_slopes,
    )

    PSD_intermed = aliasing_psd_from_coeffs(
        actuators_number,
        omega_temp_freq_interval,
        k,
        telescope_diameter,
        windspeed,
        maximum_radial_order_corrected,
        alpha=alpha,
    )

    return PSD_intermed / (optical_gain ** 2)


# Computes the final measurement-noise PSD by scaling the intermediate noise PSD
# with the optical gain factor (1/c_optg^2).

def PSD_final_meas(c_optg, sigma2_w, actuators_number, omega_temp_freq_interval):

    optical_gain = _format_modal_optical_gain(c_optg, actuators_number)

    # optical gain effects are applied in the next step, so this is an "intermediate" result
    PSD_intermed = compute_noise_PSD_intermediate(
        omega_temp_freq_interval,
        actuators_number,
        sigma2_w,
    )

    return PSD_intermed / (optical_gain ** 2)
  

# Computes the aliasing variance by applying the transfer function to the aliasing PSD 
# and integrating the output over the specified frequency interval.
# See Equation (15) (in "Semianalytical error budget for adaptive optics systems
# with pyramid wavefront sensors", Agapito and Pinna, 2019).  

def aliasing_variance(transf_funct, actuators_number, omega_temp_freq_interval,
                      c_optg, telescope_diameter, seeing, modulation_radius,
                      windspeed, maximum_radial_order_corrected, file_path_matrix_R,
                      alpha=DEFAULT_ALIASING_ALPHA, file_path_sigma_slopes=None,
                      verbose=False):

    PSD_input = PSD_final_alias(
        c_optg,
        actuators_number,
        omega_temp_freq_interval,
        telescope_diameter,
        seeing,
        modulation_radius,
        windspeed,
        maximum_radial_order_corrected,
        file_path_matrix_R,
        alpha=alpha,
        file_path_sigma_slopes=file_path_sigma_slopes,
    )
    
    variance_alias_OL, variance_alias_CL, PSD_output = compute_output_PSD_and_integrate(actuators_number, transf_funct, 
                                                                                        PSD_input, omega_temp_freq_interval)
    
    if verbose:
        print(f"Aliasing variance OL: {variance_alias_OL} nm^2")  
        print(f"Aliasing standard deviation OL: {np.sqrt(variance_alias_OL)} nm")  
        print(f"Aliasing variance CL: {variance_alias_CL} nm^2") 
        print(f"Aliasing standard deviation CL: {np.sqrt(variance_alias_CL)} nm") 

    return variance_alias_OL, variance_alias_CL, PSD_output, PSD_input 
    

# Function to compute the photon flux per frame per pixel, accounting for frame rate, 
# sub-aperture geometry, and source magnitude.

def flux_for_frame_for_pixel(photon_flux, telescope_diameter, frame_rate, magnitudo,
                             n_subaperture, pixels_per_subaperture=4,
                             verbose_flux=False, return_components=False):
    """Compute photon flux per frame at total, sub-aperture, and pixel level.

    ``photon_flux`` is interpreted as an areal density in ph/s/m^2.

    By default the function returns the flux per pixel per frame to preserve
    backward compatibility with existing callers.
    """

    flux_per_frame_density = photon_flux / frame_rate
    magnitude_scale = 10 ** (- magnitudo / 2.5)
   
    sub_aperture_side = telescope_diameter / n_subaperture
    sub_aperture_area = sub_aperture_side ** 2
    flux_total_per_frame = flux_per_frame_density * (n_subaperture ** 2) * sub_aperture_area * magnitude_scale

    flux_per_frame_per_sub_aperture \
        = flux_per_frame_density * sub_aperture_area * magnitude_scale
    
    flux_per_frame_per_sub_aperture_per_pixel \
        = flux_per_frame_per_sub_aperture / pixels_per_subaperture
        
    if verbose_flux:
        print ("\nFLUX PER FRAME (TOTAL):", flux_total_per_frame)
        print ("FLUX PER FRAME (PER SUB-APERTURE):", flux_per_frame_per_sub_aperture)
        print ("FLUX PER FRAME (PER PIXEL):", flux_per_frame_per_sub_aperture_per_pixel)

    if return_components:
        return {
            "flux_total_per_frame": flux_total_per_frame,
            "flux_per_subaperture_per_frame": flux_per_frame_per_sub_aperture,
            "flux_per_pixel_per_frame": flux_per_frame_per_sub_aperture_per_pixel,
            "sub_aperture_area": sub_aperture_area,
            "sub_aperture_side": sub_aperture_side,
        }

    return flux_per_frame_per_sub_aperture_per_pixel


# Computes the pixel variance, as described in Equation (14) in "Semianalytical error budget 
# for adaptive optics systems with pyramid wavefront sensors", Agapito and Pinna (2019). 
# Than computes the slope noise variance, using the pixel variance and weighting 
# pixel noise by their positions, as described in Equation (12) in "Semianalytical error budget 
# for adaptive optics systems with pyramid wavefront sensors", Agapito and Pinna (2019).

def compute_slope_noise_variance(F_excess, pixel_pos, sky_bkg, dark_curr, read_out_noise,
                                 photon_flux, telescope_diameter,frame_rate, magnitudo, 
                                 n_subaperture, pixels_per_subaperture=4,
                                 verbose_flux=False):
    
    n_phot_pix = flux_for_frame_for_pixel(photon_flux, telescope_diameter, frame_rate, magnitudo,
                                          n_subaperture, pixels_per_subaperture,
                                          verbose_flux=verbose_flux)
    
    pixel_pos = np.array(pixel_pos)                                            
    pixel_variance = F_excess ** 2 * (n_phot_pix + sky_bkg + dark_curr) + read_out_noise**2
    slope_variance = np.sum((pixel_pos ** 2) * pixel_variance) \
                   / ((np.sum(np.abs(pixel_pos) * n_phot_pix))** 2) 
   
    return slope_variance
 

# Function which returns the noise PSD (PSD_w), assuming that the noise w has a flat temporal
# PSD over the entire frequency range, as stated in "Semianalytical error budget 
# for adaptive optics systems with pyramid wavefront sensors", Agapito and Pinna (2019).

def compute_noise_PSD_intermediate(omega_temp_freq_interval, actuators_number, sigma2_w):
    
    PSD_w_intermed = np.zeros((actuators_number, len(omega_temp_freq_interval)))
  
    omega_interval_min = np.min(omega_temp_freq_interval)                 
    omega_interval_max = np.max(omega_temp_freq_interval)
   
    for i in range(actuators_number):

        PSD_w_intermed[i, :] = sigma2_w[i] /(omega_interval_max -  omega_interval_min) 

    return PSD_w_intermed


# Calculates the slope noise variance, extracts the propagation coefficients from the FITS
# file, and computes the measurement noise variance for each mode. 
# Then, it calculates the corresponding measurement noise PSD, to obtain the total measurement 
# variance, as described in Equation (10) (in "Semianalytical error budget 
# for adaptive optics systems with pyramid wavefront sensors", Agapito and Pinna (2019). 

def measure_variance(F_excess, pixel_pos, sky_bkg, dark_curr, read_out_noise,
                     photon_flux, telescope_diameter, frame_rate, magnitudo, n_subaperture,
                     file_path_matrix_R, transf_funct,
                     actuators_number, omega_temp_freq_interval, c_optg,
                     pixels_per_subaperture=4, verbose=False, verbose_flux=False):

    
  
    slope_noise_variance = compute_slope_noise_variance(F_excess, pixel_pos, sky_bkg, dark_curr, 
                                                        read_out_noise, photon_flux, telescope_diameter,
                                                        frame_rate, magnitudo, n_subaperture,
                                                        pixels_per_subaperture, verbose_flux=verbose_flux)
   
    p_coefficient = extract_propagation_coefficients(file_path_matrix_R)
    
    if p_coefficient is None:                                                
        
        raise RuntimeError("Propagation coefficients not loaded") 
   
    if verbose:
        print("Propagation coefficients loaded successfully.")
    
    if len(p_coefficient) < actuators_number:
        raise ValueError("Not enough propagation coefficients for the selected number of modes")

    p_coefficient = p_coefficient[:actuators_number]
    sigma2_w = p_coefficient * slope_noise_variance
    
    
    PSD_input = PSD_final_meas(
        c_optg,
        sigma2_w,
        actuators_number,
        omega_temp_freq_interval,
    )
    
    variance_meas_OL, variance_meas_CL, PSD_output = compute_output_PSD_and_integrate(actuators_number, transf_funct, 
                                                                                      PSD_input, omega_temp_freq_interval)

    if verbose:
        print(f"Measure variance OL: {variance_meas_OL} nm^2")
        print(f"Measure standard deviation OL: {np.sqrt(variance_meas_OL)} nm") 
        print(f"Measure variance CL: {variance_meas_CL} nm^2")  
        print(f"Measure standard deviation CL: {np.sqrt(variance_meas_CL)} nm") 
    
    return variance_meas_OL, variance_meas_CL, PSD_output, PSD_input 


def _compute_modal_variance_grid(
    gain_min, gain_max, omega_temp_freq_interval,
    t_0, plant_num, plant_den, telescope_diameter, fried_parameter,
    excess_noise_factor, sky_background, dark_current, readout_noise,
    photon_flux, frame_rate, magnitude, n_subaperture,
    slope_computer_weights, fitting_coeff, alpha, seeing, modulation_radius,
    wind_speed, maximum_radial_order_corrected, reconstruction_matrix_path,
    psd_turbulence, psd_windshake, sigma_slopes_path, c_optg,
    actuators_number,
    verbose_flux=False
):
    """
    Compute modal variance grid: modal_variances[mode_idx, gain_idx].
    
    This computes all modal variances ONCE for all gain values, enabling efficient
    block-wise optimization by simple summation over modal indices.
    
    Args:
        gain_min, gain_max: gain sweep range (step 0.05)
        [other parameters same as find_best_gain]
        
    Returns:
        gain_values: numpy array of gain values swept
        modal_variances: (n_modes, n_gains) array where each row is one mode's variance
                        across all gain values
    """
    gain_values = np.arange(gain_min, gain_max, 0.05)
    n_gains = len(gain_values)
    modal_variances = np.zeros((actuators_number, n_gains), dtype=float)
    
    # Precompute gain-independent components
    variance_fit_total = fitting_variance(fitting_coeff, actuators_number,
                                          telescope_diameter, fried_parameter)
    # Distribute fitting variance equally across modes
    variance_fit_per_mode = variance_fit_total / actuators_number
    
    # Sweep over all gain values
    for gain_idx, g in enumerate(gain_values):
        
        # Create gain vector with all modes set to g
        gain_vector = np.full(actuators_number, g, dtype=float)
        
        H_r_temp, H_n_meas = build_transfer_function(
            omega_temp_freq_interval,
            t_0,
            actuators_number,
            plant_num,
            plant_den,
            gain=gain_vector,
        )
        H_n_alias = H_n_meas
        
        # Compute PSDs (these are per-mode matrices)
        _, _, PSD_temporal, _ = temporal_variance(psd_turbulence, psd_windshake,
                                              H_r_temp, actuators_number,
                                              omega_temp_freq_interval)
        
        _, _, PSD_aliasing, _ = aliasing_variance(
            transf_funct=H_n_alias,
            actuators_number=actuators_number,
            omega_temp_freq_interval=omega_temp_freq_interval,
            c_optg=c_optg,
            telescope_diameter=telescope_diameter,
            seeing=seeing,
            modulation_radius=modulation_radius,
            windspeed=wind_speed,
            maximum_radial_order_corrected=maximum_radial_order_corrected,
            file_path_matrix_R=reconstruction_matrix_path,
            alpha=alpha,
            file_path_sigma_slopes=sigma_slopes_path
        )
        
        _, _, PSD_measurement, _ = measure_variance(
            F_excess=excess_noise_factor,
            pixel_pos=slope_computer_weights,
            sky_bkg=sky_background,
            dark_curr=dark_current,
            read_out_noise=readout_noise,
            photon_flux=photon_flux,
            telescope_diameter=telescope_diameter,
            frame_rate=frame_rate,
            magnitudo=magnitude,
            n_subaperture=n_subaperture,
            file_path_matrix_R=reconstruction_matrix_path,
            transf_funct=H_n_meas,
            actuators_number=actuators_number,
            omega_temp_freq_interval=omega_temp_freq_interval,
            c_optg=c_optg, verbose=False, verbose_flux=verbose_flux
        )
        
        # Integrate each mode's PSD to get modal variances
        for mode_idx in range(actuators_number):
            var_temporal_modal = integrate.simpson(PSD_temporal[mode_idx, :], omega_temp_freq_interval)
            var_aliasing_modal = integrate.simpson(PSD_aliasing[mode_idx, :], omega_temp_freq_interval)
            var_measurement_modal = integrate.simpson(PSD_measurement[mode_idx, :], omega_temp_freq_interval)
            
            modal_variances[mode_idx, gain_idx] = (
                variance_fit_per_mode +
                np.real(var_temporal_modal) +
                np.real(var_aliasing_modal) +
                np.real(var_measurement_modal)
            )
    
    return gain_values, modal_variances

    
# Function to find the gain that optimizes the total variance.
# It supports block optimization by accepting a base gain vector (frozen modes)
# and a list of modes to optimize during the current sweep.

def find_best_gain(gain_min, gain_max, omega_temp_freq_interval,
                   t_0, plant_num, plant_den, telescope_diameter, fried_parameter,
                   excess_noise_factor, sky_background, dark_current, readout_noise,
                   photon_flux, frame_rate, magnitude, n_subaperture,
                   slope_computer_weights, fitting_coeff, alpha, seeing, modulation_radius,
                   wind_speed, maximum_radial_order_corrected, reconstruction_matrix_path,
                   psd_turbulence, psd_windshake, sigma_slopes_path, c_optg,
                   actuators_number, modes_to_optimize, base_gain_vector=None,  
                   verbose=False, verbose_flux=False
                   ):
    """
    Find best gain for specified modes using modal variance grid.
    
    Computes modal variance grid once and optimizes by aggregating modes.
    If base_gain_vector is provided, modes not in modes_to_optimize are ignored
    (this is for compatibility; in modal approach, we optimize all at once).
    """
    
    # Compute modal variance grid ONCE
    gain_values, modal_variances = _compute_modal_variance_grid(
        gain_min, gain_max, omega_temp_freq_interval,
        t_0, plant_num, plant_den, telescope_diameter, fried_parameter,
        excess_noise_factor, sky_background, dark_current, readout_noise,
        photon_flux, frame_rate, magnitude, n_subaperture,
        slope_computer_weights, fitting_coeff, alpha, seeing, modulation_radius,
        wind_speed, maximum_radial_order_corrected, reconstruction_matrix_path,
        psd_turbulence, psd_windshake, sigma_slopes_path, c_optg,
        actuators_number,
        verbose_flux=verbose_flux
    )
    
    # Aggregate variances for the specified modes
    tot_variance = np.sum(modal_variances[modes_to_optimize, :], axis=0)
    
    # Find best gain
    idx_min = np.argmin(tot_variance)
    best_gain_for_selected_modes = gain_values[idx_min]
    
    if verbose:
        print("\nBest gain for selected modes =", best_gain_for_selected_modes)
        print("Minimum total variance =", tot_variance[idx_min])

    return best_gain_for_selected_modes, gain_values, tot_variance


# -----------------------------------------------------------------------------
# GAIN OPTIMIZATION SECTION
# -----------------------------------------------------------------------------

# Stability limit of the integrator g*Z/(Z-1) with a pure delay of d frames,
# i.e. of the characteristic polynomial (Z-1)*Z^d + g*Z (rounded down).
_GAIN_MAXIMUM_MAPPING = {
    1: 2.0,
    2: 1.0,
    3: 0.618,
    4: 0.445,
}

# Default fraction of the stability limit allowed in gain sweeps:
# gain margin >= 20*log10(1/0.8) = 1.9 dB.
DEFAULT_GAIN_MAX_MARGIN = 0.8

_VALID_GAIN_MODES = {
    "fixed",
    "block_optimization",
    "legacy_sweep",
}


def gain_maximum_from_total_delay(total_delay, margin=DEFAULT_GAIN_MAX_MARGIN):
    """Return the maximum sweep gain for a control delay.

    ``margin`` (0 < margin <= 1) scales the integrator stability limit:
    margin = 0.8 keeps a gain margin of at least 20*log10(1/0.8) = 1.9 dB.
    """
    if not 0.0 < margin <= 1.0:
        raise ValueError(f"margin must be in (0, 1], got {margin}")

    gain_maximum = _GAIN_MAXIMUM_MAPPING.get(total_delay)

    if gain_maximum is None:
        raise ValueError(
            f"Unsupported total_delay={total_delay}. Expected one of: "
            f"{sorted(_GAIN_MAXIMUM_MAPPING)}"
        )

    return margin * gain_maximum


def resolve_gain_mode(control):
    """Resolve the gain policy from explicit keys or legacy fallbacks."""
    gain_mode = control.get("gain_mode")

    if gain_mode is not None:
        gain_mode = str(gain_mode).strip()
        if gain_mode not in _VALID_GAIN_MODES:
            raise ValueError(
                f"Unsupported gain_mode={gain_mode!r}. Expected one of: "
                f"{sorted(_VALID_GAIN_MODES)}"
            )
        return gain_mode

    if control.get("gain_block_sizes") is not None or control.get("gain_blocks") is not None:
        return "block_optimization"

    if control.get("gain_value") is not None or control.get("gain_vector") is not None:
        return "fixed"

    gain_number = control.get("gain_n")
    if gain_number is not None:
        gain_number_array = np.asarray(gain_number).ravel()
        if gain_number_array.size == 1 and int(gain_number_array[0]) > 1:
            return "legacy_sweep"
        return "fixed"

    raise ValueError(
        "Unable to infer gain_mode. Set control.gain_mode to fixed, "
        "block_optimization, or legacy_sweep."
    )


def normalize_gain_block_sizes(gain_block_sizes, actuators_number):
    """Validate and normalize block sizes.

    ``None`` in the last position means "all remaining modes".
    ``-1`` is accepted as a backward-compatible alias for the same meaning.
    """
    block_sizes = list(np.asarray(gain_block_sizes, dtype=object).ravel())

    if len(block_sizes) == 0:
        raise ValueError("gain_block_sizes must not be empty")

    normalized = []
    remaining_index = None

    for index, block_size in enumerate(block_sizes):
        if block_size is None or (isinstance(block_size, (int, np.integer)) and int(block_size) == -1):
            if remaining_index is not None:
                raise ValueError("Only one 'remaining modes' sentinel is allowed")
            if index != len(block_sizes) - 1:
                raise ValueError("The 'remaining modes' sentinel must be the last block")
            remaining_index = index
            normalized.append(None)
            continue

        block_size = int(block_size)
        if block_size <= 0:
            raise ValueError("gain_block_sizes must contain positive integers or a single trailing null/-1")

        normalized.append(block_size)

    explicit_sum = sum(size for size in normalized if size is not None)

    if remaining_index is None:
        if explicit_sum != int(actuators_number):
            raise ValueError(
                f"gain_block_sizes sums to {explicit_sum}, but n_modes={int(actuators_number)}"
            )
        return normalized

    remaining_modes = int(actuators_number) - explicit_sum
    if remaining_modes <= 0:
        raise ValueError(
            f"gain_block_sizes leaves no remaining modes: explicit sum={explicit_sum}, "
            f"n_modes={int(actuators_number)}"
        )

    normalized[remaining_index] = remaining_modes
    return normalized


def optimize_gain_blocks(
    gain_min,
    gain_max,
    omega_temp_freq_interval,
    t_0,
    plant_num,
    plant_den,
    telescope_diameter,
    fried_parameter,
    excess_noise_factor,
    sky_background,
    dark_current,
    readout_noise,
    photon_flux,
    frame_rate,
    magnitude,
    n_subaperture,
    slope_computer_weights,
    fitting_coeff,
    alpha,
    seeing,
    modulation_radius,
    wind_speed,
    maximum_radial_order_corrected,
    reconstruction_matrix_path,
    psd_turbulence,
    psd_windshake,
    sigma_slopes_path,
    c_optg,
    actuators_number,
    gain_block_sizes,
    verbose=False,
    verbose_flux=False,
    verbose_gain=False
):
    """
    Optimize one scalar gain per block using precomputed modal variance grid.
    
    Computes modal variance grid ONCE for all modes and gain values, then
    optimizes each block by simple summation of its modal variances.
    This is significantly more efficient than the previous approach.
    """
    block_sizes = normalize_gain_block_sizes(gain_block_sizes, actuators_number)

    # Compute modal variance grid ONCE for all modes and all gain values
    gain_values, modal_variances = _compute_modal_variance_grid(
        gain_min, gain_max, omega_temp_freq_interval, 
        t_0, plant_num, plant_den, telescope_diameter, fried_parameter,
        excess_noise_factor, sky_background, dark_current, readout_noise,
        photon_flux, frame_rate, magnitude, n_subaperture,
        slope_computer_weights, fitting_coeff, alpha, seeing, modulation_radius,
        wind_speed, maximum_radial_order_corrected, reconstruction_matrix_path,
        psd_turbulence, psd_windshake, sigma_slopes_path, c_optg,
        actuators_number,
        verbose_flux=verbose_flux
    )

    gain_vector = np.zeros(actuators_number, dtype=float)
    sweep_results = []

    start_mode = 0
    for block_index, block_size in enumerate(block_sizes):
        stop_mode = start_mode + block_size
        modes_to_optimize = list(range(start_mode, stop_mode))

        # Aggregate modal variances for this block: sum over the modes in the block
        block_variances = np.sum(modal_variances[modes_to_optimize, :], axis=0)
        
        # Find best gain for this block
        idx_min = np.argmin(block_variances)
        best_gain = gain_values[idx_min]

        gain_vector[modes_to_optimize] = best_gain
        sweep_results.append({
            "label": f"Block {block_index + 1} (modes {start_mode}-{stop_mode - 1})",
            "modes": modes_to_optimize,
            "best_gain": best_gain,
            "gain_values": np.asarray(gain_values, dtype=float),
            "variances": np.asarray(block_variances, dtype=float),
        })

        start_mode = stop_mode
        
        if verbose_gain:
            
            print("\n--- Gain block optimization ---")
            print(sweep_results[-1]["label"])
            print(f"Best gain: {best_gain:.4f}")
            
    return gain_vector, sweep_results


# Function to interpolate a 1D vector to a new set of points, setting values outside the original range to 0.

def interpolate_vector(x_interpolation, x_original, vector_original):
    
    vector_interpolated = np.interp (x_interpolation, x_original, vector_original, 
                                     left = 0, right = 0) 
    
    return vector_interpolated


# Function to interpolate and normalize PSD to a new frequency interval.


def interpolate_and_normalize_psd(freqs_interpolation, freqs_original, PSD_original):

    PSD_original = np.asarray(PSD_original)

    # 1. Number of modes is determined from the original PSD shape, not from a global variable
    n_modes_available = PSD_original.shape[0]

    # 2. It uses n_modes_available to define the shape of the interpolated PSD, ensuring it matches the original data
    PSD_interpolated = np.zeros((n_modes_available, len(freqs_interpolation)))
    PSD_interpolated_normalized = np.zeros_like(PSD_interpolated)
    sigma2 = np.zeros(n_modes_available)
    sigma2_interp = np.zeros(n_modes_available)
    
    Omega_freqs_interpolation = 2 * np.pi * freqs_interpolation  
    Omega_freqs_original = 2 * np.pi * freqs_original

    for i in range(n_modes_available):

        PSD_interpolated[i, :] = interpolate_vector(Omega_freqs_interpolation, Omega_freqs_original, PSD_original[i, :])
        
        sigma2[i] = integrate.simpson(PSD_original[i, :], Omega_freqs_original)
        sigma2_interp[i] = integrate.simpson(PSD_interpolated[i, :], Omega_freqs_interpolation)

        if sigma2_interp[i] > 0:
            PSD_interpolated_normalized[i, :] = PSD_interpolated[i, :] * sigma2[i] / sigma2_interp[i]

    return PSD_interpolated_normalized


# Function to obtain the PSDs (temp, alias, meas) OL and CL 

def compute_PSD_OL_CL(
    PSD_atmo_turb,
    PSD_vibration,
    omega_temp_freq_interval,
    actuators_number,
    alpha,
    telescope_diameter,
    seeing,
    modulation_radius,
    windspeed,
    maximum_radial_order_corrected,
    c_optg,
    F_excess,
    pixel_pos,
    sky_bkg,
    dark_curr,
    read_out_noise,
    photon_flux,
    frame_rate,
    magnitudo,
    n_subaperture,
    H_r,
    H_n,
    file_path_matrix_R,
    file_path_sigma_slopes
):


    _, _, PSD_output_temp, PSD_input_temp = temporal_variance (PSD_atmo_turb, PSD_vibration, H_r,  
                                                                actuators_number, omega_temp_freq_interval)    

    
    _, _, PSD_output_alias, PSD_input_alias = aliasing_variance(
        H_n,
        actuators_number,
        omega_temp_freq_interval,
        c_optg,
        telescope_diameter,
        seeing,
        modulation_radius,
        windspeed,
        maximum_radial_order_corrected,
        file_path_matrix_R,
        alpha=alpha,
        file_path_sigma_slopes=file_path_sigma_slopes,
    )

    
    _, _, PSD_output_meas, PSD_input_meas = measure_variance(
        F_excess,
        pixel_pos,
        sky_bkg,
        dark_curr,
        read_out_noise,
        photon_flux,
        telescope_diameter,
        frame_rate,
        magnitudo,
        n_subaperture,
        file_path_matrix_R,
        H_n,
        actuators_number,
        omega_temp_freq_interval,
        c_optg,
        verbose=False, verbose_flux=False
    )
    
    return PSD_output_temp, PSD_input_temp, PSD_output_alias, PSD_input_alias, PSD_output_meas, PSD_input_meas


# Function to compute the total PSDs (temp + alias + meas) OL and CL 

def total_PSD_OL_CL(omega_temp_freq_interval, t_0, actuators_number, plant_num, plant_den,
                    PSD_atmo_turb, PSD_vibration, alpha, telescope_diameter, seeing, modulation_radius, windspeed,
                    maximum_radial_order_corrected, c_optg, F_excess, pixel_pos, sky_bkg, dark_curr, read_out_noise,
                    photon_flux, frame_rate, magnitudo, n_subaperture, temporal_frequencies, frequencies,
                    file_path_matrix_R, file_path_sigma_slopes,
                    *, gain=None, controller_num=None, controller_den=None):

    H_r, H_n = build_transfer_function(
        omega_temp_freq_interval,
        t_0,
        actuators_number,
        plant_num,
        plant_den,
        gain=gain,
        controller_num=controller_num,
        controller_den=controller_den,
    )
    
   
    PSD_out_temp, PSD_in_temp, PSD_out_alias, PSD_in_alias, PSD_out_meas, PSD_in_meas = compute_PSD_OL_CL(PSD_atmo_turb, PSD_vibration, 
                                                                                                          omega_temp_freq_interval, actuators_number, 
                                                                                                          alpha, telescope_diameter, seeing, 
                                                                                                          modulation_radius, windspeed, 
                                                                                                          maximum_radial_order_corrected, 
                                                                                                          c_optg, F_excess, pixel_pos, 
                                                                                                          sky_bkg, dark_curr, read_out_noise,
                                                                                                          photon_flux, frame_rate, magnitudo, 
                                                                                                          n_subaperture,
                                                                                                          H_r, H_n, file_path_matrix_R,  
                                                                                                          file_path_sigma_slopes)
    
    
    PSD_total_input = PSD_in_temp + PSD_in_alias + PSD_in_meas
    
    PSD_total_output = PSD_out_temp + PSD_out_alias + PSD_out_meas
    
    return PSD_total_input, PSD_total_output


# Function to compute the total variance by summing fitting variance, temporal variance, and meas variance contributions.

def total_variance(fit_err, temp_err, alias_err, meas_err, verbose=False):
    var_tot = np.real(fit_err) + np.real(temp_err) + np.real(meas_err) + np.real(alias_err)

    if verbose:
        print (f"Fitting RMS [nm]: {np.sqrt(np.real(fit_err))}")
        print (f"Temporal RMS [nm]: {np.sqrt(np.real(temp_err))}")
        print (f"Aliasing RMS [nm]: {np.sqrt(np.real(alias_err))}")
        print (f"Measurement RMS [nm]: {np.sqrt(np.real(meas_err))}")
        print (f"Total RMS [nm]: {np.sqrt(np.real(var_tot))}")
    return var_tot


# Function to integrate a modal PSD over the frequency vector and return 
# the modal variances as a 1D array.

def integrate_modal_psd(psd_matrix, omega_vector):
    psd_matrix = np.asarray(psd_matrix)
    omega_vector = np.asarray(omega_vector)

    if psd_matrix.ndim != 2:
        raise ValueError("PSD matrix must be 2D")

    if psd_matrix.shape[1] == omega_vector.size:
        axis_freq = 1
    elif psd_matrix.shape[0] == omega_vector.size:
        axis_freq = 0
    else:
        raise ValueError("PSD matrix shape is incompatible with omega vector length")

    integrated = integrate.simpson(psd_matrix, omega_vector, axis=axis_freq)
    integrated = np.real_if_close(integrated, tol=1000)

    if np.iscomplexobj(integrated):
        integrated = np.real(integrated)

    return np.asarray(integrated, dtype=float).ravel()
       











