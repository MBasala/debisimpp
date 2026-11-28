"""Tests for the water beam hardening correction (BHC).

The BHC lookup table must map what the energy-integrating detector measures
behind a water path to the linear (thin-sample) line integral.
"""

import os

import numpy as np
import pytest
import torch

from lib.forward_model.bhc import BeamHardeningCorrector
from lib.forward_model.mu_database_handler import MuDatabaseHandler
from src.debisim_pipeline import accumulate_energy_bin, signal_to_sinogram

SPECTRUM_160KV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'include', 'spectra',
    'airport_spectrum_160kV.txt')


class TestBHCLut:
    """BHC built from the shipped 160 kV spectrum and the water curve of the
    material database."""

    @pytest.fixture(scope='class')
    def mu_handler(self):
        return MuDatabaseHandler()

    @pytest.fixture(scope='class')
    def bhc(self, mu_handler):
        return BeamHardeningCorrector.from_debisim(mu_handler, SPECTRUM_160KV)

    def test_lut_strictly_increasing(self, bhc):
        assert np.all(np.diff(bhc.lut) > 0)

    def test_zero_maps_to_zero(self, bhc):
        assert bhc.correct(np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-10)

    def test_near_identity_at_small_values(self, bhc):
        """Beam hardening is negligible for thin objects: the correction is
        a small increase."""
        small = np.array([0.01, 0.05, 0.1])
        rel_increase = bhc.correct(small) / small - 1.0
        assert np.all(rel_increase >= 0)
        assert np.all(rel_increase < 0.03)

    def test_correction_increases_large_values(self, bhc):
        """A thick water path is under-estimated by the polychromatic
        measurement, the more so the thicker it is; BHC must raise it."""
        large = np.array([3.0, 5.0, 8.0])
        gain = bhc.correct(large) / large
        assert np.all(gain > 1.05)
        assert np.all(np.diff(gain) > 0)

    def test_e_eff_is_mean_detected_energy(self, bhc):
        kev, photons = np.loadtxt(SPECTRUM_160KV).T
        expected = np.sum(photons * kev * kev) / np.sum(photons * kev)
        assert bhc.e_eff == pytest.approx(expected, rel=1e-9)

    def test_mu_mono_matches_hu_reference_water_lac(self, bhc, mu_handler):
        """The linearisation target is the same water LAC the HU conversion
        uses for this spectrum."""
        photons = np.loadtxt(SPECTRUM_160KV)[:, 1]
        mu_handler.calculate_lac_hu_values('water', [photons])
        assert bhc.mu_mono == pytest.approx(
            mu_handler.material('water')['lac_1'], rel=1e-9)

    def test_correction_is_elementwise_on_sinogram_shaped_input(self, bhc):
        sino = np.random.RandomState(42).rand(10, 20, 30) * 5.0
        corrected = bhc.correct(sino)
        assert corrected.shape == sino.shape
        np.testing.assert_array_equal(
            corrected.ravel(), bhc.correct(sino.ravel()))

    def test_water_cylinder_cupping_removed(self, bhc, mu_handler):
        """Sinogram of a 20 cm water cylinder from the pipeline's detector
        model: cupped before the correction, linear in path length after."""
        kev, photons = np.loadtxt(SPECTRUM_160KV).T
        water = mu_handler.material('water')
        lac_water = water['mu'][:kev.size] * water['density']

        radius_cm = 10.0
        t = (np.arange(128) - 63.5) * 0.2
        path_cm = 2.0 * np.sqrt(np.clip(radius_cm ** 2 - t ** 2, 0.0, None))

        signal = torch.zeros(path_cm.size, dtype=torch.float64)
        for energy, n_photons, lac in zip(kev, photons * 1e6, lac_water):
            accumulate_energy_bin(signal, torch.from_numpy(lac * path_cm),
                                  n_photons, float(energy), False)
        flat_field = float(np.sum(photons * 1e6 * kev))
        mean_energy = flat_field / float(np.sum(photons * 1e6))
        sino = signal_to_sinogram(signal, flat_field, mean_energy, 0.0).numpy()

        linear = bhc.mu_mono * path_cm
        centre = path_cm.argmax()
        assert sino[centre] < 0.95 * linear[centre]
        np.testing.assert_allclose(
            bhc.correct(sino), linear, rtol=1e-6, atol=1e-9)


class TestBHCDetectorModel:
    """The LUT must linearise what the energy-integrating detector measures
    (keV bins weighted by S(E)*E, as in the forward model)."""

    def test_linearises_energy_integrated_water_signal(self):
        kev = np.arange(20.0, 121.0)
        spectrum = np.exp(-0.5 * ((kev - 60.0) / 20.0) ** 2)
        mu_water = 0.15 + 0.05 * (60.0 / kev) ** 3
        bhc = BeamHardeningCorrector(spectrum, mu_water, kev)

        weights = spectrum * kev
        paths = np.linspace(0.5, 40.0, 80)
        measured = np.array([
            -np.log(np.sum(weights * np.exp(-mu_water * L)) / np.sum(weights))
            for L in paths])

        np.testing.assert_allclose(
            bhc.mu_mono, np.sum(weights * mu_water) / np.sum(weights))
        np.testing.assert_allclose(
            bhc.correct(measured), bhc.mu_mono * paths, rtol=2e-3)
