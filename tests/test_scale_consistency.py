"""
Tests for the units of the projection -> reconstruction chain.

The pipeline projects LAC volumes in 1/mm (the scanner geometry is in mm),
multiplies the sinogram by 10 and reconstructs, which must give LAC in 1/cm
whatever the pixel size or detector pitch (``recon_params['img_scale']`` is
1.0).  The reconstruction must also be registered with the phantom.
"""

import numpy as np
import pytest


WATER_LAC_CM = 0.24


def _water_roundtrip(scanner, n_pix, radius_pix, n_slices=1):
    """Project a centred water cylinder the way the pipeline does.

    Returns the mean HU over the inner half of the reconstructed cylinder,
    the phantom (1/mm) and its sinogram."""
    x, y = np.mgrid[:n_pix, :n_pix]
    r2 = (x - n_pix // 2) ** 2 + (y - n_pix // 2) ** 2
    vol = np.zeros((n_pix, n_pix, n_slices), dtype=np.float32)
    vol[r2 <= radius_pix ** 2] = WATER_LAC_CM * 0.1          # 1/mm

    sino = scanner.run_fwd_projector(vol)
    rec = scanner.reconstruct_data(
        np.ascontiguousarray(np.moveaxis(sino, -1, 0)) * 10.0)
    assert rec.shape == (n_slices, n_pix, n_pix)

    interior = r2 <= (radius_pix // 2) ** 2
    hu = (rec[0][interior].mean() - WATER_LAC_CM) / WATER_LAC_CM * 1000
    return hu, vol, sino


# ===========================================================================
# 1. Reconstructed LAC is independent of the pixel size
# ===========================================================================

@pytest.mark.gpu
class TestMultiScaleFBP:

    # Tolerances are about 3x the measured -0.06, +1.2 and +7.4 HU; the
    # cylinder is only 5 voxels in radius at 2 mm.
    @pytest.mark.parametrize("pixel_size_mm,tol_hu",
                             [(0.5, 1.0), (1.0, 4.0), (2.0, 20.0)])
    def test_water_is_0_hu_at_all_pixel_sizes(self, pixel_size_mm, tol_hu):
        """A 20 mm water cylinder in a 64 mm field of view."""
        from debisim2.forward_model.scanner_template import create_parallel_scanner
        scanner = create_parallel_scanner(
            gantry_diameter_mm=64, pixel_size_mm=pixel_size_mm,
            n_slices=1, n_views=180)

        hu, _, _ = _water_roundtrip(
            scanner, n_pix=int(64 / pixel_size_mm),
            radius_pix=int(10 / pixel_size_mm))
        assert hu == pytest.approx(0.0, abs=tol_hu)


# ===========================================================================
# 2. Default scanner template (detector pitch differs from the pixel size)
# ===========================================================================

@pytest.mark.gpu
class TestDefaultTemplateScanner:

    def test_line_integrals_in_mm_and_water_at_0_hu(self):
        """The template geometry (1 mm voxels, 0.5 mm detector pitch), cut
        down to two detector rows."""
        from debisim2.forward_model.scanner_template import ScannerTemplate
        from debisim2.forward_model.template_default_parallelbeam_scanner import (
            machine_geometry, recon_params)

        n_pix = recon_params['image_dims'][0]
        scanner = ScannerTemplate(
            geometry='parallel', scan='circular',
            machine_dict=dict(machine_geometry, det_row_count=2),
            recon='fbp',
            recon_dict=dict(recon_params, image_dims=(n_pix, n_pix, 2)),
            pscale=1.0)
        scanner.set_recon_geometry()

        hu, vol, sino = _water_roundtrip(scanner, n_pix=n_pix, radius_pix=80,
                                         n_slices=2)
        voxel_mm = machine_geometry['gantry_diameter'] / n_pix
        det_pitch_mm = machine_geometry['det_spacing_y']
        assert sino.shape == (2, recon_params['n_views'],
                              machine_geometry['det_col_count'])

        # Every view integrates to the mass of the slice.
        np.testing.assert_allclose(
            sino[0].sum(axis=1) * det_pitch_mm,
            vol[:, :, 0].sum() * voxel_mm ** 2, rtol=2e-4)

        # Rays along the x axis through the middle of the cylinder: voxel
        # sum times voxel size, two detector columns per voxel column.
        angles = np.asarray(scanner.recon_geometry['angles'])
        view = int(np.flatnonzero(angles == 0.0)[0])
        expected = np.repeat(vol[:, :, 0].sum(axis=0) * voxel_mm,
                             int(round(voxel_mm / det_pitch_mm)))
        central = expected > 0.9 * expected.max()
        np.testing.assert_allclose(sino[0, view][central], expected[central],
                                   rtol=0.01)

        # Measured: -0.004 HU.
        assert hu == pytest.approx(0.0, abs=1.0)


# ===========================================================================
# 3. In-plane registration of the reconstruction with the phantom
# ===========================================================================

@pytest.mark.gpu
class TestReconOrientation:
    """The reconstruction must land on the same voxels as the phantom that
    was projected: GT labels, DICOM positions and RT-Struct contours are
    all taken from the phantom grid.
    """

    def test_offcenter_dot_appears_in_correct_in_plane_quadrant(self):
        """An off-center bright dot in the phantom must reconstruct to
        the SAME in-plane quadrant — never to its mirror.
        """
        from debisim2.forward_model.scanner_template import create_parallel_scanner

        n_slices = 4
        im_x = im_y = 64
        det_spacing = 2.0

        scanner = create_parallel_scanner(
            gantry_diameter_mm=int(im_x * det_spacing),
            pixel_size_mm=det_spacing,
            n_slices=n_slices, n_views=120)

        # Phantom: bright dot in the (high-X, low-Y) quadrant
        phantom = np.zeros((im_x, im_y, n_slices), dtype=np.float32)
        phantom[44:52, 12:20, 1:3] = 5.0  # im_x ~48, im_y ~16, z ~2

        sino = scanner.run_fwd_projector(phantom)
        sino_pipeline = np.ascontiguousarray(np.moveaxis(sino, -1, 0))
        rec = scanner.reconstruct_data(sino_pipeline)
        assert rec.shape == (n_slices, im_x, im_y)

        # The argmax must fall inside the phantom dot, not its mirror
        z, x, y = np.unravel_index(np.argmax(rec), rec.shape)
        assert 44 <= x < 52, f"dot at im_x 44..51 reconstructed at im_x={x}"
        assert 12 <= y < 20, f"dot at im_y 12..19 reconstructed at im_y={y}"

    def test_recon_is_not_rotated_against_phantom(self):
        """Off-centre asymmetric objects must overlap the phantom; a
        rotation by a single view step already breaks this."""
        from debisim2.forward_model.scanner_template import create_parallel_scanner

        n = 128
        scanner = create_parallel_scanner(
            gantry_diameter_mm=n, pixel_size_mm=1.0, n_slices=4, n_views=180)

        phantom = np.zeros((n, n, 4), dtype=np.float32)
        phantom[90:110, 20:30, :] = 1.0
        phantom[100:110, 20:60, :] = 1.0
        phantom[30:36, 96:102, :] = 2.0

        sino = scanner.run_fwd_projector(phantom)
        rec = scanner.reconstruct_data(
            np.ascontiguousarray(np.moveaxis(sino, -1, 0)))

        corr = np.corrcoef(rec[1].ravel(), phantom[:, :, 1].ravel())[0, 1]
        assert corr > 0.97, f"recon/phantom correlation {corr:.4f}"
