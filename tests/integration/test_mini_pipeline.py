"""
Integration test: the smallest dual-energy simulation, end to end.

A 20 mm water cylinder in a 64 x 64 x 4 volume with 32 views runs through the
dataset generator in about a second.  The tests cover what the calibration
phantom in tests/test_calibration_accuracy.py does not: saved sinograms and
reproducibility from a seed.
"""

import os

import numpy as np
import pytest

from debisim2.misc.util import flush_async_io, read_fits_data
from tests.conftest import SPECTRUM_HIGH, SPECTRUM_LOW

pytestmark = [pytest.mark.gpu, pytest.mark.gpufit]

VOXEL_MM = 2.0
CYLINDER_MM = 20


def _run_mini_pipeline(out_dir, seed=None):
    """Run a minimal single-bag pipeline; returns the simulation directory."""
    from debisim2.forward_model.scanner_template import create_parallel_scanner
    from debisim2.dataset_generator import run_xray_dataset_generator

    run_xray_dataset_generator(
        num_bags=range(1, 2),
        sim_dir=out_dir,
        scanner=create_parallel_scanner(
            gantry_diameter_mm=128, pixel_size_mm=VOXEL_MM,
            n_slices=4, n_views=32),
        xray_src_mdl=dict(num_spectra=2, kVp=160,
                          spectra=[SPECTRUM_HIGH, SPECTRUM_LOW],
                          dosage=[1e4, 8e3]),
        bag_creator_args=dict(
            phantom_mode=True,
            phantom_materials=['water'],
            phantom_grid=(1, 1),
            phantom_block_size=CYLINDER_MM,
            phantom_gap=0,
            material_list=['water'],
            liquid_list=[],
            material_pdf=[1.0],
            liquid_pdf=[],
            prevent_overlap=False),
        decomposer='cdm',
        decomposer_args=dict(cdm_solver='gpu', cdm_type='cpd',
                             projector='gpu', init_val=(0.1, 0.1)),
        save_sino=True,
        images_to_save=['gt', 'lac_1', 'lac_2'],
        compress_data=False,
        num_workers=1,
        seed=seed,
    )
    flush_async_io()
    return os.path.join(out_dir, 'simulation_001')


def _load(sim_dir, subdir, stem):
    return read_fits_data(os.path.join(sim_dir, subdir, stem + '.fits.gz'), 0)


@pytest.fixture(scope='module')
def sim_dir(tmp_path_factory):
    """Module-scoped: the simulation runs once and all tests share it."""
    return _run_mini_pipeline(str(tmp_path_factory.mktemp('mini_sim')), seed=3)


class TestOutput:

    def test_requested_files_are_written(self, sim_dir):
        expected = [
            'sl_metadata.pyc',
            'projections/sino_1.fits.gz',
            'projections/sino_2.fits.gz',
            'images/recon_image_1.fits.gz',
            'images/recon_image_2.fits.gz',
            'ground_truth/gt_label_image.fits.gz',
            'ground_truth/gt_lac_1_image.fits.gz',
            'ground_truth/gt_lac_2_image.fits.gz',
        ]
        missing = [f for f in expected
                   if not os.path.isfile(os.path.join(sim_dir, f))]
        assert not missing

    @pytest.mark.parametrize('sino, gt_lac', [('sino_1', 'gt_lac_1_image'),
                                              ('sino_2', 'gt_lac_2_image')])
    def test_saved_sinogram_holds_line_integrals(self, sim_dir, sino, gt_lac):
        """The longest chord through the cylinder is its diameter times the
        water attenuation coefficient."""
        data = _load(sim_dir, 'projections', sino)
        assert np.all(np.isfinite(data))

        lac_per_cm = _load(sim_dir, 'ground_truth', gt_lac).max()
        assert np.percentile(data, 99.5) == pytest.approx(
            lac_per_cm * CYLINDER_MM / 10, rel=0.1)

    def test_cylinder_is_reconstructed_where_it_was_placed(self, sim_dir):
        label = _load(sim_dir, 'ground_truth', 'gt_label_image') > 0
        recon = _load(sim_dir, 'images', 'recon_image_1')
        assert recon.shape == label.shape

        # 32 views at 10^4 photons: only a coarse check is possible
        assert recon[label].mean() == pytest.approx(0.0, abs=150)
        assert recon[~label].mean() < -850


class TestSeeding:
    """A bag is reproducible from (dataset seed, bag index)."""

    @staticmethod
    def _sinogram(tmp_path_factory, seed):
        sim_dir = _run_mini_pipeline(
            str(tmp_path_factory.mktemp('seeded_sim')), seed=seed)
        return _load(sim_dir, 'projections', 'sino_1')

    def test_detector_noise_follows_the_seed(self, tmp_path_factory, sim_dir):
        first = _load(sim_dir, 'projections', 'sino_1')
        again = self._sinogram(tmp_path_factory, seed=3)
        other = self._sinogram(tmp_path_factory, seed=4)

        np.testing.assert_array_equal(first, again)
        assert not np.array_equal(first, other)
