"""
End-to-end calibration of the dual-energy pipeline on a phantom of known
materials.

One simulation runs per test session: six cylinders (water and five low-Z
solids/liquids) go through bag generation, polychromatic projection with
seeded detector noise, dual-energy decomposition, beam hardening correction
and FBP.  The ground truth, the reconstructed HU / Compton / PE / Z_eff
images and the DICOM export are then compared with the material database.

Only materials without K-edges and with modest attenuation are used, so the
two-basis decomposition is expected to be accurate: the tolerances below are
a few times the measured error (noted next to each), not a loose envelope.
"""

import csv
import glob
import os
import pickle
import re

import numpy as np
import pytest
from scipy.ndimage import binary_dilation, binary_erosion

from tests.conftest import SPECTRUM_HIGH, SPECTRUM_LOW, detected_spectrum

pytestmark = [pytest.mark.gpu, pytest.mark.gpufit]

# Row-major on a 2 x 3 grid of 40 mm cylinders, 30 mm apart.  The grid has to
# fit the bag working volume (half the field of view), otherwise the phantom
# builder shrinks the cylinders.
MATERIALS = ['water', 'acrylic', 'polyethylene', 'nylon6', 'acetal', 'ethanol']

VOXEL_MM = 2.0
FOV_MM = 384
N_SLICES = 24
BLOCK_MM = 40
GAP_MM = 30


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def sim_dir(tmp_path_factory):
    """Run the calibration phantom once; returns the simulation directory."""
    from debisim2.forward_model.scanner_template import create_parallel_scanner
    from debisim2.misc.util import flush_async_io
    from debisim2.dataset_generator import run_xray_dataset_generator

    out_dir = str(tmp_path_factory.mktemp('calibration_phantom'))

    run_xray_dataset_generator(
        num_bags=range(1, 2),
        sim_dir=out_dir,
        scanner=create_parallel_scanner(
            gantry_diameter_mm=FOV_MM, pixel_size_mm=VOXEL_MM,
            n_slices=N_SLICES, n_views=360),
        xray_src_mdl=dict(num_spectra=2, kVp=160,
                          spectra=[SPECTRUM_HIGH, SPECTRUM_LOW],
                          dosage=[5e6, 4e6]),
        bag_creator_args=dict(
            phantom_mode=True,
            phantom_materials=MATERIALS,
            phantom_grid=(2, 3),
            phantom_block_size=BLOCK_MM,
            phantom_gap=GAP_MM,
            material_list=MATERIALS,
            liquid_list=[],
            material_pdf=[1.0 / len(MATERIALS)] * len(MATERIALS),
            liquid_pdf=[],
            prevent_overlap=False),
        decomposer='cdm',
        decomposer_args=dict(cdm_solver='gpu', cdm_type='cpd',
                             projector='gpu', init_val=(0.1, 0.1)),
        images_to_save=['gt', 'lac_1', 'lac_2', 'zeff', 'compton', 'pe'],
        save_sino=False,
        num_workers=1,
        dicom_output=True,
        compress_dicom=False,
        seed=11,
    )
    flush_async_io()
    return os.path.join(out_dir, 'simulation_001')


def _load_fits(sim_dir, subdir, stem):
    from astropy.io import fits
    (path,) = glob.glob(os.path.join(sim_dir, subdir, stem + '.fits*'))
    return fits.getdata(path)


@pytest.fixture(scope='module')
def ground_truth(sim_dir):
    return {name: _load_fits(sim_dir, 'ground_truth', f'gt_{name}_image')
            for name in ('label', 'zeff', 'lac_1', 'lac_2')}


@pytest.fixture(scope='module')
def images(sim_dir):
    """Reconstructed volumes: HU at 160 and 80 kVp, Compton, PE, Z_eff."""
    names = dict(hu_high='1', hu_low='2', compton='c', pe='pe', zeff='z')
    return {key: _load_fits(sim_dir, 'images', f'recon_image_{suffix}')
            for key, suffix in names.items()}


@pytest.fixture(scope='module')
def labels(sim_dir, ground_truth):
    """{material: label} taken from the metadata the simulation saved."""
    with open(os.path.join(sim_dir, 'sl_metadata.pyc'), 'rb') as f:
        metadata = pickle.load(f)
    mapping = {obj['material']: int(label) for label, obj in metadata.items()}
    assert sorted(mapping) == sorted(MATERIALS)
    return mapping


@pytest.fixture(scope='module')
def interiors(ground_truth, labels):
    """{material: mask} of each cylinder, eroded away from its edge."""
    label_volume = ground_truth['label'].astype(int)
    return {mat: binary_erosion(label_volume == lbl, iterations=3)
            for mat, lbl in labels.items()}


@pytest.fixture(scope='module')
def mu():
    from debisim2.forward_model.mu_database_handler import MuDatabaseHandler
    return MuDatabaseHandler()


def _detected_lac(mu, material, spectrum):
    """LAC (1/cm) of a thin sample seen by the energy-integrating detector."""
    kev, w = detected_spectrum(spectrum)
    curve = mu.material(material, 'mu') * mu.material(material, 'density')
    return np.sum(w * curve[kev.astype(int) - 10])


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------

class TestGroundTruth:

    def test_every_material_has_its_own_cylinder(self, ground_truth, labels):
        label_volume = ground_truth['label'].astype(int)
        assert set(np.unique(label_volume)) == {0, *labels.values()}

        # 40 mm diameter, 40 mm long cylinder in voxels
        expected = np.pi * (BLOCK_MM / VOXEL_MM / 2) ** 2 * BLOCK_MM / VOXEL_MM
        for mat, lbl in labels.items():
            assert np.sum(label_volume == lbl) == pytest.approx(
                expected, rel=0.02), mat

    @pytest.mark.parametrize('material', MATERIALS)
    def test_zeff_image_holds_database_value(self, ground_truth, labels, mu,
                                             material):
        voxels = ground_truth['zeff'][ground_truth['label'] == labels[material]]
        np.testing.assert_allclose(voxels, mu.material(material, 'z'),
                                   rtol=1e-5)

    @pytest.mark.parametrize('material', MATERIALS)
    @pytest.mark.parametrize('image, spectrum', [('lac_1', SPECTRUM_HIGH),
                                                 ('lac_2', SPECTRUM_LOW)])
    def test_lac_image_is_detector_weighted_attenuation(
            self, ground_truth, labels, mu, material, image, spectrum):
        voxels = ground_truth[image][ground_truth['label'] == labels[material]]
        np.testing.assert_allclose(
            voxels, _detected_lac(mu, material, spectrum), rtol=1e-4)

    def test_air_is_zero_in_every_image(self, ground_truth):
        air = ground_truth['label'] == 0
        for name in ('zeff', 'lac_1', 'lac_2'):
            assert not np.any(ground_truth[name][air]), name


# ---------------------------------------------------------------------------
# Reconstructed images
# ---------------------------------------------------------------------------

class TestReconstruction:

    def test_images_are_registered_with_ground_truth(self, images,
                                                     ground_truth):
        """Objects appear in the same voxels as their labels (measured
        correlation: 1.00)."""
        obj = images['hu_high'] > -500
        truth = ground_truth['label'] > 0
        assert np.corrcoef(obj.ravel(), truth.ravel())[0, 1] > 0.98

    # measured: +4.0 HU at 160 kVp, +9.3 HU at 80 kVp
    @pytest.mark.parametrize('image, tol', [('hu_high', 12), ('hu_low', 20)])
    def test_water_is_zero_hu(self, images, interiors, image, tol):
        assert images[image][interiors['water']].mean() == pytest.approx(
            0.0, abs=tol)

    @pytest.mark.parametrize('image', ['hu_high', 'hu_low'])
    def test_air_is_minus_1000_hu(self, images, ground_truth, image):
        """The image is clipped at -1000 HU, so noise lifts the mean of air
        (measured: -996 HU) but an offset would also lift the median."""
        air = ~binary_dilation(ground_truth['label'] > 0, iterations=6)
        air_hu = images[image][air]
        assert np.median(air_hu) == pytest.approx(-1000.0, abs=1)
        assert air_hu.mean() == pytest.approx(-1000.0, abs=12)

    # measured error: at most 0.11 %
    @pytest.mark.parametrize('material', MATERIALS)
    def test_compton_coefficient(self, images, interiors, mu,
                                 ideal_decomposition, material):
        _, compton = ideal_decomposition(
            mu.material(material, 'mu') * mu.material(material, 'density'))
        assert images['compton'][interiors[material]].mean() == pytest.approx(
            compton, rel=0.005)

    # measured error: at most 1.1 % (water)
    @pytest.mark.parametrize('material', MATERIALS)
    def test_photoelectric_coefficient(self, images, interiors, mu,
                                       ideal_decomposition, material):
        pe, _ = ideal_decomposition(
            mu.material(material, 'mu') * mu.material(material, 'density'))
        assert images['pe'][interiors[material]].mean() == pytest.approx(
            pe, rel=0.03)

    # measured error: at most 0.54 % (polyethylene)
    @pytest.mark.parametrize('material', MATERIALS)
    def test_effective_atomic_number(self, images, interiors, mu, material):
        assert images['zeff'][interiors[material]].mean() == pytest.approx(
            mu.material(material, 'z'), rel=0.015)


# ---------------------------------------------------------------------------
# DICOM export
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def dicom_dir(sim_dir):
    return os.path.join(sim_dir, 'images', 'dicom')


@pytest.fixture(scope='module')
def rtstruct(dicom_dir):
    import pydicom
    return pydicom.dcmread(os.path.join(dicom_dir, 'rtstruct.dcm'))


class TestDicomExport:

    @pytest.mark.parametrize('series, image', [('series_160kV', 'hu_high'),
                                               ('series_80kV', 'hu_low')])
    def test_pixels_are_the_reconstructed_hu(self, dicom_dir, images,
                                             series, image):
        import pydicom
        files = sorted(glob.glob(os.path.join(dicom_dir, series, '*.dcm')))
        assert len(files) == N_SLICES

        for z in (0, N_SLICES // 2, N_SLICES - 1):
            ds = pydicom.dcmread(files[z])
            assert int(ds.InstanceNumber) == z + 1
            hu = (ds.pixel_array * float(ds.RescaleSlope)
                  + float(ds.RescaleIntercept))
            # DICOM stores [row=Y, col=X]; values are truncated to int16
            np.testing.assert_allclose(hu, images[image][:, :, z].T, atol=1.0)

    def test_geometry_tags_match_the_scanner(self, dicom_dir):
        import pydicom
        ds = pydicom.dcmread(
            os.path.join(dicom_dir, 'series_160kV', 'slice_0000.dcm'))
        n = int(FOV_MM / VOXEL_MM)
        assert (ds.Rows, ds.Columns) == (n, n)
        assert [float(v) for v in ds.PixelSpacing] == [VOXEL_MM, VOXEL_MM]
        assert float(ds.SliceThickness) == VOXEL_MM
        assert float(ds.SpacingBetweenSlices) == VOXEL_MM
        assert ds.Modality == 'CT'
        assert ds.RescaleType == 'HU'
        assert int(ds.KVP) == 160

    def test_roi_manifest_lists_every_material(self, dicom_dir, labels, mu):
        with open(os.path.join(dicom_dir, 'roi_manifest.csv')) as f:
            rows = {row['material']: row for row in csv.DictReader(f)}

        assert sorted(rows) == sorted(MATERIALS)
        for mat, row in rows.items():
            assert int(row['label']) == labels[mat]
            assert float(row['z_eff']) == pytest.approx(mu.material(mat, 'z'))
            assert float(row['density']) == pytest.approx(
                mu.material(mat, 'density'))

    def test_rtstruct_describes_every_material(self, rtstruct, mu):
        described = {}
        for obs in rtstruct.RTROIObservationsSequence:
            desc = obs.ROIObservationDescription
            material = re.search(r'material=(\S+?);', desc).group(1)
            described[material] = float(
                re.search(r'z_eff=([\d.eE+-]+)', desc).group(1))

        assert sorted(described) == sorted(MATERIALS)
        for mat, z_eff in described.items():
            assert z_eff == pytest.approx(mu.material(mat, 'z'), rel=1e-3)

    def test_contours_outline_the_labelled_cylinders(self, rtstruct,
                                                     ground_truth, labels):
        """Each ROI contour is centred on its ground-truth cylinder and lies
        on slices where the cylinder exists."""
        label_volume = ground_truth['label'].astype(int)
        names = {roi.ROINumber: roi.ROIName
                 for roi in rtstruct.StructureSetROISequence}

        checked = set()
        for roi_contour in rtstruct.ROIContourSequence:
            name = names[roi_contour.ReferencedROINumber]
            lbl = int(re.match(r'phantom_block_(\d+)_', name).group(1))
            voxels = np.argwhere(label_volume == lbl)
            centre_mm = voxels.mean(axis=0) * VOXEL_MM
            z_range_mm = (voxels[:, 2].min() * VOXEL_MM,
                          voxels[:, 2].max() * VOXEL_MM)

            assert len(roi_contour.ContourSequence) > 0, name
            for contour in roi_contour.ContourSequence:
                pts = np.array(contour.ContourData, dtype=float).reshape(-1, 3)
                contour_centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
                np.testing.assert_allclose(contour_centre[:2], centre_mm[:2],
                                           atol=VOXEL_MM, err_msg=name)
                assert z_range_mm[0] <= pts[0, 2] <= z_range_mm[1], name
            checked.add(lbl)

        assert checked == set(labels.values())
