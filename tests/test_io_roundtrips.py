"""
Tests for the shared I/O thread pool and for the output mode (per-file or
monolithic archive) selected by the DEBISimPipeline constructor.

FITS / DICOM round trips live in test_data_io.py, the archive itself in
test_monolithic_archive.py.
"""

import os

import pytest

from debisim2 import SPECTRA_DIR
from debisim2.forward_model.scanner_template import create_parallel_scanner
from debisim2.misc.util import _get_io_pool
from debisim2.pipeline import DEBISimPipeline


class TestIOPool:

    def test_pool_is_singleton(self):
        """Async writes share one pool, so one flush sees all of them."""
        assert _get_io_pool() is _get_io_pool()


class TestPipelineConstructor:
    """Construct a DEBISimPipeline with a real (small) scanner and the
    shipped dual-energy spectra; nothing is projected."""

    @pytest.fixture
    def pipeline_args(self, tmp_path):
        scanner = create_parallel_scanner(
            gantry_diameter_mm=128, pixel_size_mm=2.0,
            n_slices=4, n_views=32)
        xray_source = dict(
            num_spectra=2, kVp=160,
            spectra=[os.path.join(SPECTRA_DIR, 'airport_spectrum_160kV.txt'),
                     os.path.join(SPECTRA_DIR, 'airport_spectrum_80kV.txt')],
            dosage=[1e4, 8e3])
        return str(tmp_path / 'sim_001'), scanner, xray_source

    def test_default_constructor_writes_individual_files(self, pipeline_args):
        pipeline = DEBISimPipeline(*pipeline_args)
        assert pipeline.monolithic_output is False
        assert pipeline.archive is None

    def test_monolithic_constructor_starts_archive_writer(self, pipeline_args):
        pipeline = DEBISimPipeline(*pipeline_args, monolithic_output=True,
                                   compression_threads=2)
        try:
            assert pipeline.monolithic_output is True
            assert pipeline.compress_data is False
            assert pipeline.archive._writer.is_alive()
        finally:
            pipeline.archive.close()
        assert not pipeline.archive._writer.is_alive()
