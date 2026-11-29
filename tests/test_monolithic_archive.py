"""
Tests for MonolithicArchive — RAM-aware streaming archive writer with
parallel serialization, auto-selecting zstd/pigz/gzip.

Verifies:
  - FITS, NPZ, pickle and raw data survive the archive round-trip
  - The writer thread stops on close, and close can be repeated
  - An aggressive RAM limit flushes without deadlock or data loss
"""

import io
import pickle
import tarfile

import numpy as np
import pytest
from astropy.io import fits

from debisim2.misc.util import MonolithicArchive


# ---------------------------------------------------------------------------
# Helpers — open the archive the writer actually produced, regardless of
# which compressor was chosen (zstd / pigz / gzip).
# ---------------------------------------------------------------------------

def _read_archive(path):
    """Return ``{member name: bytes}`` for an archive of any format."""
    if path.endswith('.zst'):
        import zstandard
        with open(path, 'rb') as fh:
            stream = zstandard.ZstdDecompressor().stream_reader(fh)
            with tarfile.open(fileobj=stream, mode='r|') as tar:
                return {m.name: tar.extractfile(m).read() for m in tar}
    mode = 'r:gz' if path.endswith('.gz') else 'r'
    with tarfile.open(path, mode=mode) as tar:
        return {m.name: tar.extractfile(m).read() for m in tar}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def open_archive(tmp_path):
    """Factory for MonolithicArchive instances; an archive whose test failed
    before reaching ``close()`` is closed at teardown so that its writer
    thread does not outlive the test."""
    opened = []

    def _open(**kwargs):
        ar = MonolithicArchive(str(tmp_path / 'test_output.tar.gz'), **kwargs)
        opened.append(ar)
        return ar

    yield _open
    for ar in opened:
        if ar._writer.is_alive():
            ar.close()


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def small_volume(rng):
    return rng.random((8, 8, 4), dtype=np.float32)


# ===========================================================================
# Basic lifecycle
# ===========================================================================

class TestArchiveLifecycle:

    def test_empty_archive_is_valid(self, open_archive):
        ar = open_archive()
        ar.close()
        assert _read_archive(ar.path) == {}

    def test_close_is_idempotent(self, open_archive):
        """A second close neither raises nor damages the archive."""
        ar = open_archive()
        ar.add_raw('readme.txt', b'payload')
        ar.close()
        ar.close()
        assert _read_archive(ar.path) == {'readme.txt': b'payload'}

    def test_writer_thread_terminates(self, open_archive):
        ar = open_archive()
        assert ar._writer.is_alive()
        ar.close()
        assert not ar._writer.is_alive()


# ===========================================================================
# FITS round-trip
# ===========================================================================

class TestFitsRoundTrip:

    def test_fits_data_survives(self, open_archive, small_volume):
        ar = open_archive()
        ar.add_fits('data/test.fits', small_volume)
        ar.close()

        members = _read_archive(ar.path)
        assert list(members) == ['data/test.fits']
        loaded = fits.getdata(io.BytesIO(members['data/test.fits']), ext=0)
        np.testing.assert_allclose(loaded, small_volume, rtol=1e-5)

    def test_multiple_fits_files(self, open_archive, rng):
        ar = open_archive()
        vols = {}
        for i in range(5):
            v = rng.random((4, 4, 2), dtype=np.float32)
            name = f'images/recon_{i}.fits'
            ar.add_fits(name, v)
            vols[name] = v
        ar.close()

        members = _read_archive(ar.path)
        assert sorted(members) == sorted(vols)
        for name, expected in vols.items():
            loaded = fits.getdata(io.BytesIO(members[name]), ext=0)
            np.testing.assert_allclose(loaded, expected, rtol=1e-5)

    def test_compressed_fits(self, open_archive, small_volume):
        """compress=True is honored (CompImageHDU instead of PrimaryHDU)."""
        ar = open_archive()
        ar.add_fits('compressed.fits', small_volume, compress=True)
        ar.close()

        raw = _read_archive(ar.path)['compressed.fits']
        loaded = fits.getdata(io.BytesIO(raw), ext=1)  # CompImageHDU
        np.testing.assert_allclose(loaded, small_volume, rtol=1e-5)


# ===========================================================================
# NPZ round-trip
# ===========================================================================

class TestNpzRoundTrip:

    def test_npz_data_survives(self, open_archive, rng):
        arr1 = rng.random((10, 10), dtype=np.float32)
        arr2 = np.arange(20, dtype=np.int32)

        ar = open_archive()
        ar.add_npz('projections/sino_c.npz', compton=arr1, pe=arr2)
        ar.close()

        raw = _read_archive(ar.path)['projections/sino_c.npz']
        data = np.load(io.BytesIO(raw))
        np.testing.assert_array_equal(data['compton'], arr1)
        np.testing.assert_array_equal(data['pe'], arr2)


# ===========================================================================
# Pickle round-trip
# ===========================================================================

class TestPickleRoundTrip:

    def test_pickle_survives(self, open_archive):
        obj = {'label': 4, 'material': 'water', 'nested': [1, 2, 3]}
        ar = open_archive()
        ar.add_pickle('metadata.pyc', obj)
        ar.close()

        assert pickle.loads(_read_archive(ar.path)['metadata.pyc']) == obj


# ===========================================================================
# Mixed types
# ===========================================================================

class TestMixedTypes:

    def test_all_types_in_one_archive(self, open_archive, small_volume):
        ar = open_archive()
        ar.add_fits('images/recon.fits', small_volume)
        ar.add_npz('projections/sino.npz', data=small_volume[:, :, 0])
        ar.add_pickle('meta.pyc', {'key': 'value'})
        ar.add_raw('readme.txt', b'DEBISim2 output archive')
        ar.close()

        members = _read_archive(ar.path)
        assert sorted(members) == ['images/recon.fits', 'meta.pyc',
                                   'projections/sino.npz', 'readme.txt']
        assert members['readme.txt'] == b'DEBISim2 output archive'


# ===========================================================================
# RAM pressure: a very low limit forces a flush on every add
# ===========================================================================

class TestRAMPressure:

    def test_large_volume_survives(self, open_archive, rng):
        vol = rng.random((64, 64, 32), dtype=np.float32)
        ar = open_archive(ram_limit_fraction=0.0001)
        ar.add_fits('large.fits', vol)
        ar.close()

        raw = _read_archive(ar.path)['large.fits']
        np.testing.assert_allclose(
            fits.getdata(io.BytesIO(raw), ext=0), vol, rtol=1e-5)

    def test_many_files_under_pressure(self, open_archive, rng):
        ar = open_archive(ram_limit_fraction=0.0001)
        names = [f'vol_{i:03d}.fits' for i in range(20)]
        for name in names:
            ar.add_fits(name, rng.random((8, 8, 4), dtype=np.float32))
        ar.close()

        assert sorted(_read_archive(ar.path)) == names
