"""
Tests of the parallel-beam projector, the FBP reconstructor and the
spectrum-weighted LAC / HU reference values.

Conventions exercised here:
  * ``scanner.run_fwd_projector(vol)`` takes ``(x, y, slices)`` and returns
    ``(det_rows, n_views, det_cols)``; rays of the 0 degree view travel along
    the first volume axis.
  * the geometry is in mm, so sinogram values are ``LAC * path length in mm``.
  * the pipeline hand-off to FBP is ``np.moveaxis(sino, -1, 0)``.
  * ``scanner.reconstruct_data(sino)`` returns ``(n_slices, x, y)`` in the
    LAC units of the projected volume, registered with it.

Phantoms are centred on the rotation axis, which lies between the two middle
voxels at index ``(n - 1) / 2``.
"""

import numpy as np
import pytest

from debisim2.forward_model.mu_database_handler import MuDatabaseHandler
from debisim2.forward_model.scanner_template import create_parallel_scanner


# ===========================================================================
# Helpers and fixtures
# ===========================================================================

def _radius_map(n):
    """Distance (voxels) of every voxel of an n x n slice from the axis."""
    x, y = np.mgrid[:n, :n]
    c = (n - 1) / 2
    return np.hypot(x - c, y - c)


def _disc(n, radius, lac, n_slices=1):
    """(n, n, n_slices) volume holding a centred cylinder of the given LAC."""
    vol = np.zeros((n, n, n_slices), dtype=np.float32)
    vol[_radius_map(n) <= radius] = lac
    return vol


def _roundtrip(scanner, vol):
    """Project and reconstruct with the pipeline's sinogram hand-off."""
    sino = scanner.run_fwd_projector(vol)
    return scanner.reconstruct_data(np.moveaxis(sino, -1, 0))


@pytest.fixture(scope="module")
def small_scanner():
    """64 mm FOV, 2 mm voxels, 4 slices, 90 views."""
    return create_parallel_scanner(
        gantry_diameter_mm=64, pixel_size_mm=2.0, n_slices=4, n_views=90)


@pytest.fixture(scope="module")
def scanner_256():
    """256 mm FOV, 2 mm voxels, 1 slice, 360 views (128 x 128 image)."""
    return create_parallel_scanner(
        gantry_diameter_mm=256, pixel_size_mm=2.0, n_slices=1, n_views=360)


@pytest.fixture
def small_cylinder():
    """32 x 32 x 4 volume, cylinder of radius 6 voxels and LAC 0.2."""
    return _disc(32, 6, 0.2, n_slices=4)


# ===========================================================================
# Forward projection
# ===========================================================================

@pytest.mark.gpu
class TestForwardProjection:
    """Shape, zero response, linearity and sign of the forward projector."""

    def test_projection_shape(self, small_scanner, small_cylinder):
        sino = small_scanner.run_fwd_projector(small_cylinder)
        assert sino.shape == (4, 90, 32)   # (det_rows, n_views, det_cols)

    def test_empty_volume_zero_projection(self, small_scanner):
        vol = np.zeros((32, 32, 4), dtype=np.float32)
        sino = small_scanner.run_fwd_projector(vol)
        np.testing.assert_allclose(sino, 0.0, atol=1e-6)

    def test_projection_linearity(self, small_scanner, small_cylinder):
        """proj(2 * vol) == 2 * proj(vol)."""
        sino_1x = small_scanner.run_fwd_projector(small_cylinder).copy()
        sino_2x = small_scanner.run_fwd_projector(small_cylinder * 2.0)
        assert sino_1x.max() > 1.0
        np.testing.assert_allclose(sino_2x, sino_1x * 2.0,
                                   rtol=1e-5, atol=1e-6)

    def test_projection_nonnegative(self, small_scanner, small_cylinder):
        sino = small_scanner.run_fwd_projector(small_cylinder)
        assert sino.min() >= -1e-6


@pytest.mark.gpu
class TestProjectionAnalytical:
    """Forward projection against closed-form line integrals (in mm)."""

    LAC = 0.3
    RADIUS_PX = 40
    PIXEL_MM = 2.0

    @pytest.fixture(scope="class")
    def cylinder_sino(self, scanner_256):
        """(n_views, det_cols) sinogram of the centred cylinder."""
        vol = _disc(128, self.RADIUS_PX, self.LAC)
        return scanner_256.run_fwd_projector(vol)[0].copy()

    @staticmethod
    def _det_offsets_mm(n_det, pixel_mm):
        return (np.arange(n_det) - (n_det - 1) / 2) * pixel_mm

    def test_axis_aligned_block_gives_exact_path_length(self, scanner_256):
        """A box seen along a volume axis projects to LAC * thickness.

        The box spans 40 voxels (80 mm) along x and 60 voxels (120 mm)
        along y.  Rays of the 0 degree view run along x, rays of the
        270 degree view along y.
        """
        vol = np.zeros((128, 128, 1), dtype=np.float32)
        vol[44:84, 34:94, 0] = self.LAC
        sino = scanner_256.run_fwd_projector(vol)[0]
        angles = np.rad2deg(scanner_256.recon_geometry['angles'])

        for angle, first, last, path_mm in ((0.0, 34, 93, 80.0),
                                            (270.0, 44, 83, 120.0)):
            view = int(np.argmin(np.abs(angles - angle)))
            assert angles[view] == pytest.approx(angle, abs=1e-6)
            expected = np.zeros(128)
            expected[first:last + 1] = self.LAC * path_mm
            # measured error: 2e-7 relative
            np.testing.assert_allclose(sino[view], expected,
                                       rtol=1e-4, atol=1e-4)

    def test_cylinder_profile_matches_radon_transform(self, cylinder_sino):
        """p(d) = 2 * LAC * sqrt(R^2 - d^2) for every view."""
        r_mm = self.RADIUS_PX * self.PIXEL_MM
        d_mm = self._det_offsets_mm(cylinder_sino.shape[1], self.PIXEL_MM)
        analytical = 2.0 * self.LAC * np.sqrt(
            np.clip(r_mm ** 2 - d_mm ** 2, 0.0, None))

        # Single views see the staircase edge of the voxelised cylinder
        # (measured: 1.6 % for |d| <= 0.6 R); the view average does not
        # (measured: 0.09 % for |d| <= 0.8 R).
        inner = np.abs(d_mm) <= 0.6 * r_mm
        np.testing.assert_allclose(
            cylinder_sino[:, inner],
            np.broadcast_to(analytical[inner],
                            cylinder_sino[:, inner].shape),
            rtol=0.03)
        wide = np.abs(d_mm) <= 0.8 * r_mm
        np.testing.assert_allclose(cylinder_sino[:, wide].mean(axis=0),
                                   analytical[wide], rtol=0.003)

    def test_projection_zero_outside_cylinder(self, cylinder_sino):
        d_mm = self._det_offsets_mm(cylinder_sino.shape[1], self.PIXEL_MM)
        outside = np.abs(d_mm) > (self.RADIUS_PX + 2) * self.PIXEL_MM
        assert outside.sum() >= 40
        np.testing.assert_allclose(cylinder_sino[:, outside], 0.0, atol=1e-6)

    def test_every_view_conserves_total_attenuation(self, cylinder_sino):
        """The detector integral of each view equals the integral of the
        LAC over the slice (sum of voxels * voxel area)."""
        n_voxels = np.count_nonzero(_radius_map(128) <= self.RADIUS_PX)
        expected = self.LAC * n_voxels * self.PIXEL_MM ** 2
        view_integrals = cylinder_sino.sum(axis=1) * self.PIXEL_MM
        # measured error: 0.05 %
        np.testing.assert_allclose(view_integrals, expected, rtol=0.002)


# ===========================================================================
# FBP reconstruction
# ===========================================================================

@pytest.mark.gpu
class TestFBPReconstruction:
    """Shape and trivial responses of the reconstructor."""

    def test_reconstruction_shape(self, small_scanner, small_cylinder):
        rec = _roundtrip(small_scanner, small_cylinder)
        assert rec.shape == (4, 32, 32)   # (n_slices, x, y)

    def test_zero_sinogram_zero_reconstruction(self, small_scanner):
        sino = np.zeros((32, 4, 90), dtype=np.float32)
        rec = small_scanner.reconstruct_data(sino)
        np.testing.assert_allclose(rec, 0.0, atol=1e-6)

    def test_multislice_roundtrip_recovers_lac(self, small_scanner,
                                               small_cylinder):
        """Every slice of a 4-slice cylinder comes back at its LAC with an
        empty background inside the scan circle."""
        rec = _roundtrip(small_scanner, small_cylinder)
        radius = _radius_map(32)
        background = (radius >= 10) & (radius <= 15)
        for z in range(rec.shape[0]):
            # measured: +0.15 % inside, 0.012 % of the LAC outside
            assert rec[z][radius <= 2].mean() == pytest.approx(0.2, rel=0.005)
            assert rec[z][background].mean() == pytest.approx(
                0.0, abs=0.001 * 0.2)

    def test_fbp_superposition(self):
        """recon(a + b) == recon(a) + recon(b)."""
        scanner = create_parallel_scanner(
            gantry_diameter_mm=64, pixel_size_mm=2.0, n_slices=1, n_views=90)
        vol_a = np.zeros((32, 32, 1), dtype=np.float32)
        vol_a[8:14, 10:18, 0] = 0.3
        vol_b = np.zeros((32, 32, 1), dtype=np.float32)
        vol_b[18:24, 14:22, 0] = 0.2

        rec_a = _roundtrip(scanner, vol_a)
        rec_b = _roundtrip(scanner, vol_b)
        rec_sum = _roundtrip(scanner, vol_a + vol_b)

        assert rec_sum.max() > 0.25
        # measured: 6e-8 absolute
        np.testing.assert_allclose(rec_sum, rec_a + rec_b, atol=3e-7)


@pytest.mark.gpu
class TestReconstructionAnalytical:
    """Project and reconstruct uniform cylinders on a 128 x 128 image and
    compare with the phantom."""

    def test_reconstructed_lac_matches_input(self, scanner_256):
        lac, radius_px = 0.25, 25
        rec = _roundtrip(scanner_256, _disc(128, radius_px, lac))[0]
        interior = rec[_radius_map(128) <= radius_px // 4]
        # measured: +0.02 %
        assert interior.mean() == pytest.approx(lac, rel=0.001)

    def test_reconstructed_exterior_near_zero(self, scanner_256):
        lac, radius_px = 0.25, 25
        rec = _roundtrip(scanner_256, _disc(128, radius_px, lac))[0]
        radius = _radius_map(128)
        exterior = rec[(radius >= radius_px + 5) & (radius <= 62)]
        # Measured: mean 0.001 % of the LAC; largest single voxel 2.3 %
        # (Gibbs ringing next to the sharp edge of the cylinder).
        assert exterior.mean() == pytest.approx(0.0, abs=0.001 * lac)
        assert np.abs(exterior).max() < 0.03 * lac

    def test_reconstructed_contrast_two_materials(self, scanner_256):
        """Core and shell of two concentric cylinders keep their LAC ratio."""
        lac_inner, lac_outer = 0.5, 0.2
        r_inner, r_outer = 10, 30
        vol = _disc(128, r_outer, lac_outer)
        vol[_radius_map(128) <= r_inner] = lac_inner
        rec = _roundtrip(scanner_256, vol)[0]

        radius = _radius_map(128)
        core = rec[radius <= r_inner // 2].mean()
        shell = rec[(radius >= r_inner + 5) & (radius <= r_outer - 5)].mean()
        # measured: 0.03 % (core +0.03 %, shell +0.002 %)
        assert core / shell == pytest.approx(lac_inner / lac_outer, rel=0.001)

    def test_hu_water_after_full_chain(self, scanner_256):
        """A water cylinder reconstructs to 0 HU against the database's
        reference LAC of water."""
        mu = MuDatabaseHandler()
        spectrum = np.zeros(151)
        spectrum[50] = 1.0   # 60 keV line
        mu.calculate_lac_hu_values('water', [spectrum])
        water_lac = mu.material('water')['lac_1']

        radius_px = 25
        rec = _roundtrip(scanner_256, _disc(128, radius_px, water_lac))[0]
        interior = rec[_radius_map(128) <= radius_px // 4]
        hu = (interior.mean() - water_lac) / water_lac * 1000.0
        # measured: +0.2 HU
        assert hu == pytest.approx(0.0, abs=1.0)


# ===========================================================================
# LAC / HU reference values from spectra
# ===========================================================================

class TestLACComputation:
    """MuDatabaseHandler.calculate_lac_hu_values: curves start at 10 keV
    with 1 keV bins and are weighted by spectrum * energy (energy
    integrating detector)."""

    @staticmethod
    def _line_spectrum(*kev):
        spectrum = np.zeros(151)
        spectrum[[e - 10 for e in kev]] = 1.0
        return spectrum

    def test_monochromatic_lac_is_mu_times_density(self):
        mu = MuDatabaseHandler()
        mu.calculate_lac_hu_values('water', [self._line_spectrum(60)])
        water = mu.material('water')
        assert water['lac_1'] == pytest.approx(
            float(water['mu'][50]) * float(water['density']), rel=1e-6)

    def test_two_line_spectrum_is_energy_weighted(self):
        """Equal photon counts at 30 and 100 keV are weighted 30 : 100."""
        mu = MuDatabaseHandler()
        mu.calculate_lac_hu_values('water', [self._line_spectrum(30, 100)])
        water = mu.material('water')
        mu_30, mu_100 = float(water['mu'][20]), float(water['mu'][90])
        expected = (30 * mu_30 + 100 * mu_100) / 130 * float(water['density'])
        assert mu_30 > 1.5 * mu_100   # the weighting is observable
        assert water['lac_1'] == pytest.approx(expected, rel=1e-6)

    def test_hu_reference_values(self):
        """Water is 0 HU, air about -1000 HU, Teflon follows its LAC; one
        value per spectrum of the list."""
        mu = MuDatabaseHandler()
        spectra = [self._line_spectrum(60), self._line_spectrum(100)]
        for name in ('water', 'air', 'teflon'):
            mu.calculate_lac_hu_values(name, spectra)
        water, air, teflon = (mu.material(m)
                              for m in ('water', 'air', 'teflon'))
        for k in ('1', '2'):
            assert water['HU_' + k] == pytest.approx(0.0, abs=1e-9)
            assert air['HU_' + k] == pytest.approx(-1000.0, abs=2.0)
            assert teflon['HU_' + k] == pytest.approx(
                (teflon['lac_' + k] / water['lac_' + k] - 1.0) * 1000.0,
                rel=1e-9)
            assert teflon['HU_' + k] > 500.0
        assert water['lac_2'] < water['lac_1']
