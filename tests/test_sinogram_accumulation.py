"""
Tests for the sinogram accumulation chain of the forward model.

The energy loop of ``generate_polychromatic_ct_projection`` models an
energy-integrating detector.  For every keV bin ``e`` it projects the LAC
volume and calls

    accumulate_energy_bin(signal, line_integrals, n_photons, e, noise)

and finally converts the accumulated signal with

    signal_to_sinogram(signal, flat_field, mean_energy, electronic_noise)

These tests drive those two functions, and the scanner's projector and
reconstructor, directly.
"""

import numpy as np
import pytest
import torch

from src.debisim_pipeline import accumulate_energy_bin, signal_to_sinogram


PIXEL_MM = 2.0
N_PIX = 32


@pytest.fixture(scope="module")
def test_scanner():
    """32x32x1 parallel-beam scanner with 2 mm pixels."""
    from lib.forward_model.scanner_template import create_parallel_scanner
    return create_parallel_scanner(
        gantry_diameter_mm=N_PIX * PIXEL_MM,
        pixel_size_mm=PIXEL_MM,
        n_slices=1,
        n_views=90,
    )


def _cylinder(lac, radius=8):
    """Centred cylinder of the given LAC in a 32x32x1 volume."""
    x, y = np.mgrid[:N_PIX, :N_PIX]
    vol = np.zeros((N_PIX, N_PIX, 1), dtype=np.float32)
    vol[(x - N_PIX // 2) ** 2 + (y - N_PIX // 2) ** 2 <= radius ** 2, 0] = lac
    return vol


def _monochromatic_sinogram(line_integrals, n_photons=1e5, energy_kev=60.0):
    """Noiseless single-bin detector chain; ``line_integrals`` is kept."""
    signal = torch.zeros(line_integrals.shape, dtype=torch.float32)
    accumulate_energy_bin(signal, torch.as_tensor(line_integrals.copy()),
                          n_photons, energy_kev, add_poisson_noise=False)
    return signal_to_sinogram(signal, n_photons * energy_kev, energy_kev,
                              electronic_noise_std=0.0).numpy()


# ===========================================================================
# Forward projection of one keV bin
# ===========================================================================

@pytest.mark.gpu
class TestPerKeVProjection:

    def test_axis_aligned_view_gives_line_integrals_in_mm(self, test_scanner):
        """In the view along the phantom's x axis every ray crosses whole
        voxels, so the sinogram is the voxel sum times the voxel size."""
        vol = np.zeros((N_PIX, N_PIX, 1), dtype=np.float32)
        vol[8:20, 10:14, 0] = 0.024
        vol[20:26, 4:24, 0] = 0.012

        sino = test_scanner.run_fwd_projector(vol)
        assert sino.shape == (1, 90, N_PIX)

        angles = np.asarray(test_scanner.recon_geometry['angles'])
        view = int(np.flatnonzero(angles == 0.0)[0])
        expected = vol[:, :, 0].sum(axis=0) * PIXEL_MM
        np.testing.assert_allclose(sino[0, view], expected,
                                   rtol=1e-5, atol=1e-6)


# ===========================================================================
# Detector signal accumulation and log conversion (noiseless)
# ===========================================================================

class TestDetectorChain:

    def test_bin_adds_transmitted_energy_to_signal(self):
        """Each bin adds n_photons * exp(-p) * E to what is already there."""
        p = np.array([0.0, 0.5, 1.0, 2.0])
        signal = torch.full((4,), 7.0, dtype=torch.float32)
        accumulate_energy_bin(signal, torch.as_tensor(p, dtype=torch.float32),
                              1e5, 60.0, add_poisson_noise=False)
        np.testing.assert_allclose(signal.numpy(),
                                   7.0 + 1e5 * 60.0 * np.exp(-p), rtol=1e-6)

    @pytest.mark.parametrize("n_photons", [1e3, 1e5, 1e7])
    @pytest.mark.parametrize("energy_kev", [20.0, 150.0])
    def test_monochromatic_sinogram_equals_line_integrals(self, n_photons,
                                                          energy_kev):
        """With one bin the photon count and the energy weight cancel."""
        p = np.linspace(0.0, 3.0, 301, dtype=np.float32)
        sino = _monochromatic_sinogram(p, n_photons, energy_kev)
        np.testing.assert_allclose(sino, p, atol=5e-6)

    def test_polychromatic_sinogram_is_energy_weighted(self):
        """sino = -log(sum_e n_e E_e exp(-mu_e t) / sum_e n_e E_e).

        Weighting the bins by photon count alone would give 0.476 instead
        of 0.428 at t = 2.
        """
        mu = np.array([0.30, 0.20, 0.15])
        n_photons = np.array([3e4, 2e4, 1e4])
        energy = np.array([40.0, 70.0, 110.0])
        thickness = np.array([0.0, 0.5, 2.0, 10.0, 25.0])

        signal = torch.zeros(thickness.size, dtype=torch.float32)
        for mu_e, n_e, e in zip(mu, n_photons, energy):
            accumulate_energy_bin(
                signal, torch.as_tensor(thickness * mu_e, dtype=torch.float32),
                n_e, e, add_poisson_noise=False)
        flat_field = float(np.sum(n_photons * energy))
        sino = signal_to_sinogram(signal, flat_field,
                                  flat_field / n_photons.sum(), 0.0).numpy()

        weights = n_photons * energy
        expected = -np.log(
            (weights * np.exp(-np.outer(thickness, mu))).sum(axis=1)
            / weights.sum())
        np.testing.assert_allclose(sino, expected, atol=2e-6)


# ===========================================================================
# Projector -> detector chain -> reconstruction (noiseless, monochromatic)
# ===========================================================================

@pytest.mark.gpu
class TestEndToEndSinogramChain:

    def test_monochromatic_chain_recovers_projection(self, test_scanner):
        """One noiseless bin returns the projector's line integrals."""
        proj = test_scanner.run_fwd_projector(_cylinder(0.024))
        np.testing.assert_allclose(_monochromatic_sinogram(proj), proj,
                                   atol=5e-6)

    def test_full_roundtrip_with_reconstruction(self, test_scanner):
        """LAC volume (1/mm) -> sinogram -> x10 -> FBP gives LAC in 1/cm."""
        lac_cm = 0.24
        radius = 8
        proj = test_scanner.run_fwd_projector(_cylinder(lac_cm * 0.1, radius))
        sinogram = _monochromatic_sinogram(proj) * 10.0

        rec = test_scanner.reconstruct_data(
            np.ascontiguousarray(np.moveaxis(sinogram, -1, 0)))
        assert rec.shape == (1, N_PIX, N_PIX)

        x, y = np.mgrid[:N_PIX, :N_PIX]
        interior = ((x - N_PIX // 2) ** 2 + (y - N_PIX // 2) ** 2
                    <= (radius // 2) ** 2)
        # Measured +0.12 %.
        np.testing.assert_allclose(rec[0][interior].mean(), lac_cm,
                                   rtol=0.004)


# ===========================================================================
# Detector noise model (energy-integrating detector)
# ===========================================================================

class TestDetectorNoiseModel:
    """Quantum noise is Poisson in photon counts whatever the photon energy;
    electronic noise and the starvation floor are expressed in photons."""

    N_PIX = 200_000

    def _sinogram(self, n_photons, energy_kev, electronic_noise_std=0.0,
                  line_integral=0.0):
        from src.debisim_pipeline import (accumulate_energy_bin,
                                          signal_to_sinogram)
        torch.manual_seed(0)
        signal = torch.zeros(self.N_PIX, dtype=torch.float32, device='cpu')
        line_integrals = torch.full((self.N_PIX,), line_integral,
                                    dtype=torch.float32, device='cpu')
        accumulate_energy_bin(signal, line_integrals, n_photons, energy_kev,
                              add_poisson_noise=True)
        return signal_to_sinogram(signal, n_photons * energy_kev, energy_kev,
                                  electronic_noise_std).numpy()

    @pytest.mark.parametrize("energy_kev", [20.0, 150.0])
    def test_quantum_noise_is_set_by_photon_count(self, energy_kev):
        n_photons = 1e4
        sino = self._sinogram(n_photons, energy_kev)
        assert abs(sino.mean()) < 1e-3
        np.testing.assert_allclose(sino.std(), 1 / np.sqrt(n_photons),
                                   rtol=0.02)

    def test_electronic_noise_adds_in_quadrature(self):
        n_photons, sigma_e = 1e4, 50.0
        sino = self._sinogram(n_photons, 60.0, electronic_noise_std=sigma_e)
        expected = np.sqrt(n_photons + sigma_e ** 2) / n_photons
        np.testing.assert_allclose(sino.std(), expected, rtol=0.02)

    @pytest.mark.parametrize("energy_kev", [20.0, 150.0])
    def test_starved_ray_saturates_at_log_photon_count(self, energy_kev):
        n_photons = 1e4
        sino = self._sinogram(n_photons, energy_kev, line_integral=50.0)
        np.testing.assert_allclose(sino, np.log(n_photons), rtol=1e-5)
