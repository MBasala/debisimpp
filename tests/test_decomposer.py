"""
Unit tests for the CDM dual-energy decomposer: the initial-value estimator,
the Compton / photoelectric basis functions, Z_eff, and the inversion of the
energy-integrating detector model.
"""

import os

import numpy as np
import pytest

from lib.decomposer.cdm_decomposer import CDMDecomposer, estimate_init_val
from lib.misc.ctlib import (effective_atomic_number, klein_nishina,
                            photoelectric)

SPECTRA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'include', 'spectra')


class TestInitValEstimate:
    """estimate_init_val returns [PE, Compton] = [20 %, 80 %] of the mean
    positive sinogram value, floored at [0.01, 0.05]."""

    @pytest.mark.parametrize("scale", [0.1, 0.5, 1.0])
    def test_splits_mean_of_positive_values(self, scale):
        sino_h = np.full((10, 20), 0.8 * scale)
        sino_l = np.full((10, 20), 1.2 * scale)
        # Air rays (<= 0.01) must not dilute the mean.
        sino_h[:3] = 0.0
        sino_l[:, :5] = 0.005

        init_val = estimate_init_val(sino_h, sino_l)

        assert init_val.dtype == np.float32
        np.testing.assert_allclose(
            init_val, [0.2 * scale, 0.8 * scale], rtol=1e-6)

    def test_empty_sinograms_use_fallback_mean(self):
        """Without any positive value the mean defaults to 0.5."""
        zeros = np.zeros((10, 20))
        np.testing.assert_allclose(
            estimate_init_val(zeros, zeros), [0.1, 0.4], rtol=1e-6)

    def test_weak_sinograms_are_floored(self):
        weak = np.full((10, 20), 0.02)
        np.testing.assert_allclose(
            estimate_init_val(weak, weak), [0.01, 0.05], rtol=1e-6)


class TestBasisFunctions:
    """Klein-Nishina and photoelectric basis functions."""

    def test_klein_nishina_decreases_with_energy(self):
        kn = klein_nishina(np.array([20.0, 40, 60, 80, 100, 120]))
        assert np.all(np.diff(kn) < 0)

    def test_klein_nishina_low_energy_limit(self):
        """The un-normalised KN function tends to 4/3 at low energy; to first
        order in alpha = E / 511 keV it is 4/3 * (1 - 2 * alpha)."""
        kev = np.array([1.0, 2.0, 5.0, 10.0])
        alpha = kev / 511.0
        np.testing.assert_allclose(
            klein_nishina(kev), 4.0 / 3.0 * (1.0 - 2.0 * alpha), rtol=6e-3)

    def test_photoelectric_is_inverse_cube_normalized_at_60kev(self):
        """PE basis is (60/E)^3."""
        np.testing.assert_allclose(
            photoelectric(np.array([30.0, 60.0, 120.0])),
            [8.0, 1.0, 0.125], rtol=1e-10)


class TestZeffComputation:
    """effective_atomic_number as a function of the PE / Compton ratio."""

    def test_zeff_increases_with_pe_compton_ratio(self):
        z_low = effective_atomic_number(10.0, 10.0)
        z_high = effective_atomic_number(100.0, 10.0)
        assert z_high > z_low

    def test_zeff_zero_compton_returns_zero(self):
        """Zero Compton gives Z_eff = 0, not inf / nan."""
        z = effective_atomic_number(np.array([1.0, 2.0]),
                                    np.array([0.0, 0.0]))
        np.testing.assert_array_equal(z, [0.0, 0.0])


class TestEnergyIntegratingRoundTrip:
    """The decomposer must invert what the forward model measures: an
    energy-integrating detector weights every keV bin by S(E)*E."""

    def test_two_basis_material_is_recovered(self):
        pytest.importorskip("pygpufit.gpufit")

        spec_h = os.path.join(SPECTRA_DIR, 'airport_spectrum_160kV.txt')
        spec_l = os.path.join(SPECTRA_DIR, 'airport_spectrum_80kV.txt')

        def measured(spec_file, a_c, a_p):
            kev, photons = np.loadtxt(spec_file).T
            weights = photons * kev
            transmission = np.exp(-(a_c * klein_nishina(kev)
                                    + a_p * photoelectric(kev)))
            return -np.log(np.sum(weights * transmission) / np.sum(weights))

        a_c = np.array([0.5, 2.0, 4.0])
        a_p = np.array([0.1, 0.5, 1.5])
        sino_h = np.array([measured(spec_h, c, p) for c, p in zip(a_c, a_p)])
        sino_l = np.array([measured(spec_l, c, p) for c, p in zip(a_c, a_p)])

        decomposer = CDMDecomposer(spec_h, spec_l,
                                   photon_count_low=1e7,
                                   photon_count_high=1e7,
                                   nangs=1, nbins=3, projector='cpu')
        got_p, got_c = decomposer.decompose_dect_sinograms(
            sino_h, sino_l, solver='vec')

        np.testing.assert_allclose(got_c, a_c, rtol=1e-3)
        np.testing.assert_allclose(got_p, a_p, rtol=1e-3)
