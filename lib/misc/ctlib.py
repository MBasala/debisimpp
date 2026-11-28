#!/usr/bin/env python

# ------------------------------------------------------------------------------
"""ctlib: Module containing functions useful for handling, processing and 
          analyzing ct image/sinogram data."""

__author__      = "Ankit Manerikar"
__copyright__   = "Copyright (C) 2020, Robot Vision Lab"
__date__        = "12th January, 2021"
__credits__     = ["Ankit Manerikar", "Fangda Li"]
__license__     = "Public Domain"
__version__     = "2.0.0"
__maintainer__  = ["Ankit Manerikar", "Fangda Li"]
__email__       = ["amanerik@purdue.edu", "li1208@purdue.edu"]
__status__      = "Prototype"
# ------------------------------------------------------------------------------

import numpy as np
from numpy import dot, isscalar, linalg, log, vectorize, vstack, zeros


def klein_nishina(e):
    """
    ----------------------------------------------------------------------------
    Calculate the Klein-Nishina basis function

    :param e - energy level
    :return Klein-Nishina cs value
    ----------------------------------------------------------------------------
    """

    a = e * 1.0 / 510.975
    opa = 1 + a
    op2a = 1 + 2 * a
    op3a = 1 + 3 * a
    t1 = 2 * opa / op2a
    t2 = 1 / a *  log(op2a)
    t3 = t2 / 2
    t4 = op3a / op2a ** 2

    return opa / (a ** 2) * (t1 - t2) + t3 - t4
# ------------------------------------------------------------------------------


def photoelectric(e):
    """
    ----------------------------------------------------------------------------
    Calculate the Photoelectric basis function

    :param e:   e - energy level
    :return: PE basis value
    ----------------------------------------------------------------------------
    """
    # Normalized: PE(e) / PE(60) = (60/e)^3
    # Makes PE(60) = 1.0, comparable to KN(60) ~ 1.09 for balanced
    # Jacobian columns in the LM optimizer.
    return (60.0 / e) ** 3

# ------------------------------------------------------------------------------


# Vectorization of the PE and Klein-nishina basis functions
compton_basis =  vectorize(klein_nishina)
pe_basis      =  vectorize(photoelectric)


# Effective atomic number from a Compton / photoelectric decomposition:
#
#     Z_eff = ZEFF_K * (PE / Compton) ** (1 / ZEFF_EXPONENT)
#
# with the PE basis normalised to 1 at 60 keV (see photoelectric()).  K and
# the exponent are calibrated on ideal dual-energy decompositions of the
# elements Z = 5..20 with the shipped 80-160 kVp spectrum pairs (maximum
# error 2.3 %).  With the same exponent, Z_eff of a mixture is the
# electron-fraction power law (sum_i f_i Z_i^n)^(1/n) that the material
# database uses for the ground truth (MuDatabaseHandler.effective_z).
ZEFF_EXPONENT = 3.25
ZEFF_K = 13.94


def effective_atomic_number(img_p, img_c):
    """
    ----------------------------------------------------------------------------
    Generate Z_eff image

    :param  img_p   - photoelectric image
    :param  img_c   - compton image
    :return img_z   - Z_eff image
    ---------------------------------------------------------------------"""

    if  isscalar(img_p) and  isscalar(img_c):
        return ZEFF_K * (img_p / img_c) ** (1 / ZEFF_EXPONENT)
    else:
        img_p = np.abs(img_p)
        img_c = np.abs(img_c)
        img_z =  zeros(img_c.shape)
        nz = img_c.nonzero()
        img_z[nz] = ZEFF_K * (img_p[nz] / img_c[nz]) ** (1 / ZEFF_EXPONENT)
        return img_z
# --------------------------------------------------------------------------


def calculate_pe_compton_coeffs(kev_range, mu_spectrum, density=1.0):
    """
    ----------------------------------------------------------------------------
    Get a least squares estimates of Photoelectric and compton efficients for
    a given LAC curve.

    :param kev_range:       keV energy range
    :param mu_spectrum:     mu spectrum over the given energy range
    :param density:         density of material if MAC curve is provided.
    :return: compton_value, pe_value - Compton, PE coefficients
    ----------------------------------------------------------------------------
    """

    c_basis   = compton_basis(kev_range)
    p_basis   = pe_basis(kev_range)
    basis_mat =  vstack((c_basis, p_basis)).T
    results =  dot( linalg.pinv(basis_mat), mu_spectrum.T)
    results *= density
    return results
# ------------------------------------------------------------------------------
