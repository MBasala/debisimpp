"""
Constructor tests for DEBISimPipeline with a mocked scanner and material
database: the pipeline module and the dataset generator must import, and
__init__ must set up the output directories, the keV range and the
collaborators without a GPU, ASTRA or real data.
"""

import os

import numpy as np
import pytest
from unittest import mock

from lib.bag_generator.shape_list_handle import ShapeListHandle
from src.debisim_pipeline import DEBISimPipeline


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_scanner():
    """Create a minimal mock ScannerTemplate with required attributes."""
    scanner = mock.MagicMock()
    scanner.machine_geometry = {
        'scanner_name': 'parallel_custom',
        'gantry_diameter': 512,
        'det_col_count': 512,
        'det_row_count': 1,
        'det_spacing_y': 1.0,
        'det_spacing_x': 1.0,
        'source_origin': 500.0,
        'origin_det': 500.0,
        'n_views': 720,
        'anode_angle': 12.0,
    }
    scanner.recon_geometry = {
        'n_views': 720,
        'image_dims': (512, 512, 350),
    }
    scanner.recon_params = {
        'image_dims': (512, 512, 350),
        'n_views': 720,
        'recon_algorithm': 'fbp',
        'recon_filter': 'ram-lak',
    }
    scanner.geom = 'parallel'
    scanner.scan = 'circular'
    scanner.pscale = 1.0
    scanner.proj_geom = {}
    scanner.proj_geom2d = {}
    return scanner


@pytest.fixture
def mock_xray_source(tmp_path):
    """Single-spectrum X-ray source with a synthetic 10-130 keV spectrum
    file (keV, intensity)."""
    spec_data = np.column_stack([
        np.arange(10, 131),
        np.random.default_rng(0).random(121),
    ])
    spec_file = str(tmp_path / 'spectrum_130kV.txt')
    np.savetxt(spec_file, spec_data)

    return dict(
        num_spectra=1,
        kVp=130,
        spectra=[spec_file],
        dosage=[2e5],
    )


@pytest.fixture
def mock_mu_handler():
    """Create a mock MuDatabaseHandler."""
    mu = mock.MagicMock()
    mu.material.return_value = {
        'compton': 0.1,
        'pe': 0.01,
        'z': 13.0,
        'density': 2.7,
        'lac_1': 0.5,
        'lac_2': 0.6,
        'mu': np.zeros(121),
    }
    return mu


@pytest.fixture
def make_pipeline(tmp_path, mock_scanner, mock_xray_source, mock_mu_handler):
    def _make():
        return DEBISimPipeline(
            sim_path=str(tmp_path / 'sim_001'),
            scanner_model=mock_scanner,
            xray_source_model=mock_xray_source,
            mu_handler=mock_mu_handler,
        )
    return _make


# ---------------------------------------------------------------------------
# Import resolution
# ---------------------------------------------------------------------------

def test_dataset_generator_module_imports():
    """Fails with ImportError when the multi-bag driver references a missing
    module or symbol; nothing else in the CPU suite imports it."""
    import src.debisim_dataset_generator  # noqa: F401


# ---------------------------------------------------------------------------
# Pipeline instantiation
# ---------------------------------------------------------------------------

class TestPipelineInit:
    """DEBISimPipeline.__init__ with mocked dependencies."""

    def test_init_creates_subdirectories(self, tmp_path, make_pipeline):
        make_pipeline()
        for subdir in ['images', 'projections', 'ground_truth']:
            assert os.path.isdir(tmp_path / 'sim_001' / subdir)

    def test_init_stores_scanner_geometry(self, make_pipeline):
        pipeline = make_pipeline()
        assert pipeline.scanner_geometry['gantry_diameter'] == 512
        assert pipeline.scanner_geometry['det_col_count'] == 512

    def test_init_computes_kev_range(self, make_pipeline):
        pipeline = make_pipeline()
        assert pipeline.keV_range[0] == 10
        assert pipeline.keV_range[-1] == 130
        assert len(pipeline.keV_range) == 121

    def test_init_with_scalar_kvp(self, make_pipeline):
        assert make_pipeline().maxkV == 130

    def test_init_with_list_kvp(self, make_pipeline, mock_xray_source):
        """A dual-energy kVp list resolves to its maximum."""
        spec_file = mock_xray_source['spectra'][0]
        mock_xray_source['kVp'] = [95, 130]
        mock_xray_source['spectra'] = [spec_file, spec_file]
        mock_xray_source['dosage'] = [1.85e5, 2e5]
        mock_xray_source['num_spectra'] = 2

        assert make_pipeline().maxkV == 130

    def test_init_sets_shape_list_handle(self, make_pipeline):
        assert isinstance(make_pipeline().slh, ShapeListHandle)

    def test_init_uses_provided_mu_handler(self, make_pipeline,
                                           mock_mu_handler):
        assert make_pipeline().mu is mock_mu_handler
