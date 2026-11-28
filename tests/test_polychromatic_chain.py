"""
Tests for the polychromatic response of the energy-integrating detector.

Water is pushed through the detector model of the forward model
(``accumulate_energy_bin`` / ``signal_to_sinogram``) with a real 160 kV
spectrum.  The water LAC that ``MuDatabaseHandler.calculate_lac_hu_values``
provides for the HU conversion must be the thin-sample limit of what that
detector measures; both weight every keV bin by ``S(E) * E``.
"""

import os

import numpy as np
import pytest
import torch

from lib.forward_model.mu_database_handler import MuDatabaseHandler
from src.debisim_pipeline import accumulate_energy_bin, signal_to_sinogram


SPECTRUM_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                             'include', 'spectra',
                             'airport_spectrum_160kV.txt')
PHOTON_COUNT = 1e6


@pytest.fixture(scope="module")
def mu_db():
    return MuDatabaseHandler()


@pytest.fixture(scope="module")
def spectrum_160kv():
    """(keV, photons per keV bin) of the 160 kV airport spectrum."""
    kev, photons = np.loadtxt(SPECTRUM_FILE).T
    return kev, photons


@pytest.fixture(scope="module")
def water_lac(mu_db, spectrum_160kv):
    """Water LAC (1/cm) in the keV bins of the spectrum."""
    kev, _ = spectrum_160kv
    water = mu_db.material('water')
    return np.asarray(water['mu'], dtype=np.float64)[:kev.size] \
        * float(water['density'])


def _detector_sinogram(path_cm, lac_per_kev, spectrum, dtype=torch.float32):
    """Noiseless sinogram of slabs of thickness ``path_cm``, accumulated
    over the keV bins the way the pipeline's energy loop does."""
    kev, photons = spectrum
    path = torch.as_tensor(np.asarray(path_cm), dtype=dtype)
    signal = torch.zeros_like(path)
    flat_field = 0.0
    photon_sum = 0.0
    for e, s, lac in zip(kev, photons, lac_per_kev):
        n_photons = PHOTON_COUNT * s
        accumulate_energy_bin(signal, path * float(lac), n_photons, float(e),
                              add_poisson_noise=False)
        flat_field += n_photons * e
        photon_sum += n_photons
    return signal_to_sinogram(signal, flat_field, flat_field / photon_sum,
                              electronic_noise_std=0.0).numpy()


class TestWaterThroughDetector:

    def test_reference_lac_is_thin_sample_limit_of_detector(
            self, mu_db, spectrum_160kv, water_lac):
        """The HU reference LAC of water equals what the detector measures
        for a thin water layer, so thin water reconstructs to 0 HU."""
        mu_db.calculate_lac_hu_values('water', [spectrum_160kv[1]])
        reference_lac = mu_db.material('water')['lac_1']

        path_cm = 1e-3
        sino = _detector_sinogram([path_cm], water_lac, spectrum_160kv,
                                  dtype=torch.float64)
        np.testing.assert_allclose(sino[0] / path_cm, reference_lac,
                                   rtol=1e-4)
        assert mu_db.material('water')['HU_1'] == pytest.approx(0.0, abs=1e-9)

    def test_beam_hardening_of_water(self, spectrum_160kv, water_lac):
        """Thick water follows the S(E)*E weighted Beer-Lambert sum, so its
        effective LAC falls with thickness."""
        kev, photons = spectrum_160kv
        path_cm = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0])

        sino = _detector_sinogram(path_cm, water_lac, spectrum_160kv)

        weights = photons * kev
        expected = -np.log(
            (weights * np.exp(-np.outer(path_cm, water_lac))).sum(axis=1)
            / weights.sum())
        np.testing.assert_allclose(sino, expected, rtol=2e-5)
        assert np.all(np.diff(sino / path_cm) < 0)

    def test_air_gives_zero_sinogram(self, spectrum_160kv, water_lac):
        sino = _detector_sinogram(np.zeros(4), water_lac, spectrum_160kv)
        np.testing.assert_allclose(sino, 0.0, atol=1e-6)
