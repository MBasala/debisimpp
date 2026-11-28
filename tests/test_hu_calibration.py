"""
Tests for the HU reference: the water LAC must be computed from the spectra
actually used, and it must be the LAC the forward model's detector measures.
"""

import os

import numpy as np
import pytest
import torch

from lib.forward_model.mu_database_handler import MuDatabaseHandler
from lib.forward_model.scanner_template import (create_parallel_scanner,
                                                default_scanner_parallel)
from src.debisim_pipeline import accumulate_energy_bin, signal_to_sinogram

SPECTRA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', 'include', 'spectra')


class TestHUCalibration:

    @pytest.mark.parametrize("pixel_size_mm", [0.5, 1.0, 2.0, 4.0])
    def test_custom_scanner_has_no_fixed_water_lac(self, pixel_size_mm):
        """mu_w=None makes the pipeline compute the water LAC from the
        spectra; img_scale=1.0 leaves the reconstruction unscaled."""
        scanner = create_parallel_scanner(
            gantry_diameter_mm=1024, pixel_size_mm=pixel_size_mm,
            n_slices=100)
        assert scanner.recon_params['mu_w'] is None
        assert scanner.recon_params['img_scale'] == pytest.approx(1.0)

    def test_default_template_has_no_fixed_water_lac(self):
        assert default_scanner_parallel.recon_params['mu_w'] is None
        assert default_scanner_parallel.recon_params['img_scale'] == \
            pytest.approx(1.0)

    def test_water_lac_matches_thin_slab_detector_signal(self):
        """lac_1 / lac_2 from calculate_lac_hu_values equal the line integral
        per cm that the energy-integrating detector model of the pipeline
        measures behind a thin water slab, so water reconstructs to 0 HU."""
        spectra = [
            np.loadtxt(os.path.join(SPECTRA_DIR, name))
            for name in ('example_spectrum_130kV.txt',
                         'example_spectrum_95kV.txt')]
        mu = MuDatabaseHandler()
        mu.calculate_lac_hu_values('water', [s[:, 1] for s in spectra])
        water = mu.material('water')

        thickness_cm = 1e-3
        for key, spectrum in zip(('lac_1', 'lac_2'), spectra):
            kev, photons = spectrum.T
            photons = photons * 1e6
            lac_water = water['mu'][:kev.size] * water['density']

            signal = torch.zeros(1, dtype=torch.float64)
            for energy, n_photons, lac in zip(kev, photons, lac_water):
                accumulate_energy_bin(
                    signal,
                    torch.tensor([lac * thickness_cm], dtype=torch.float64),
                    n_photons, float(energy), False)
            flat_field = float(np.sum(photons * kev))
            mean_energy = flat_field / float(np.sum(photons))
            sino = signal_to_sinogram(signal, flat_field, mean_energy, 0.0)

            assert water[key] == pytest.approx(
                sino.item() / thickness_cm, rel=1e-5), key

        # The softer 95 kV beam is attenuated more strongly.
        assert water['lac_2'] > water['lac_1']
