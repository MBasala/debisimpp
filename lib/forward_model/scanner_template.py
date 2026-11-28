#!/usr/bin/env python

# ------------------------------------------------------------------------------
"""scanner_template.py: Module for generating geometric forward model templates
                       for different CT scanner geometries with user specified
                       geometric specifications. The template sets up functions
                       for forward projection to create X-ray sinogram data as
                       well as functions for reconstructing from data collected
                       by the specified scanner geometries.
"""
# ------------------------------------------------------------------------------

__author__    = "Ankit Manerikar"
__copyright__ = "Copyright (C) 2023, Robot Vision Lab"
__date__      = "6th April, 2023"
__credits__   = ["Ankit Manerikar", "Fangda Li"]
__license__   = "Public Domain"
__version__   = "2.0.0"
__maintainer__= ["Ankit Manerikar", "Fangda Li"]
__email__     = ["amanerik@purdue.edu", "li1208@purdue.edu"]
__status__    = "Prototype"
# ------------------------------------------------------------------------------


"""
--------------------------------------------------------------------------------
Module description:

The class ScannerTemplate() builds the forward model of a parallel-beam CT
scanner from user-specified geometric and reconstruction parameters. It
creates the ASTRA [1, 2] geometry of the scanner and sets up methods

(i) to forward project baggage volumes to create scanner projections
(ii) to reconstruct volumetric data from CT projections (FBP)

1. W. van Aarle, W. J. Palenstijn, J. Cant, E. Janssens, F. Bleichrodt, A.
Dabravolski, J. De Beenhouwer, K. J. Batenburg, and J. Sijbers, 'Fast and
Flexible X-ray Tomography Using the ASTRA Toolbox', Optics Express, 24(22),
25129-25147, (2016), http://dx.doi.org/10.1364/OE.24.025129

2. W. van Aarle, W. J. Palenstijn, J. De Beenhouwer, T. Altantzis, S. Bals,
K. J. Batenburg, and J. Sijbers, 'The ASTRA Toolbox: A platform for advanced
algorithm development in electron tomography', Ultramicroscopy, 157, 35-47,
(2015), http://dx.doi.org/10.1016/j.ultramic.2015.05.002

Usage:

> ---------------------------------------------------------------------------->
import numpy as np
from lib.forward_model.scanner_template import create_parallel_scanner

scanner = create_parallel_scanner(gantry_diameter_mm=512, pixel_size_mm=1.0,
                                  n_slices=350, n_views=720)

vol_img = np.zeros((512, 512, 350), dtype=np.float32)   # LAC volume
vol_img[200:250, 250:280, 100:300] = 0.1

ct_projn = scanner.run_fwd_projector(vol_img)            # (rows, views, cols)
recon_img = scanner.reconstruct_data(np.moveaxis(ct_projn, -1, 0))
> ---------------------------------------------------------------------------->

The machine and reconstruction dictionaries are described by the templates
template_default_parallelbeam_scanner.py and
template_default_two_view_parallelbeam.py. The dimensions of the input
images/projections must match the geometric specifications used for
initializing the scanner.
--------------------------------------------------------------------------------
"""

import os
import time

from lib import EXAMPLE_DIR
from lib.misc.util import get_logger
import astra
import astra.experimental  # noqa: F401 — needed for direct_FP3D GPU path
import torch
import numpy as np
from numpy import linspace, transpose, deg2rad, mod

import lib.forward_model.template_default_parallelbeam_scanner as default_scanner_parallel
import lib.forward_model.template_default_two_view_parallelbeam as default_two_view_parallel

# =============================================================================
# Default machine geometry and reconstruction parameters

default_machine_geometry = default_scanner_parallel.machine_geometry
default_recon_params     = default_scanner_parallel.recon_params
# =============================================================================



class ScannerTemplate(object):

    """
    ---------------------------------------------------------------------------
    Class for generating geometric forward model templates for different CT 
    scanner geometries with user specified geometric specifications. The 
    template sets up functions for forward projection to create X-ray sinogram 
    data as well as functions for reconstructing from data collected by the 
    specified scanner geometries.
    
    Methods:
    __init__()              - Constructor
    set_recon_geometry      - Creates geometric model based on specifications 
                              provided during initialization
    run_fwd_projector       - Perform forward projection on input 3D data to
                              generate X-ray projection data  
    reconstruct_data        - Reconstructs 3D volumetric image from input 
                              projection data
    
    Attributes:
    recon_geometry          - dictionary for reconstruction geometry
    machine_geometry        - dictionary for machine geometry
    recon_params            - dictionary for user-specified reconst. parameters
    proj_geom               - ASTRA object created by the class instance
    ---------------------------------------------------------------------------
    """

    machine_geometry = None # Machine geometry
    recon_geometry   = None # Reconstruction geometry

    def __init__(self,
                 geometry='parallel',
                 scan='circular',
                 machine_dict=None,
                 recon='fbp',
                 recon_dict=None,
                 pscale=1.0,
                 logfile=None):
        """
        -----------------------------------------------------------------------
        Constructor for ScannerTemplate(). Only parallel-beam scanners with
        FBP reconstruction are implemented.

        :param geometry:        type of scanner geometry: 'parallel'
        :param scan:            scanner data acquisition path, kept with the
                                scanner description: 'circular'
        :param machine_dict:    dictionary for machine geometry
        :param recon:           reconstruction algorithm: 'fbp'
        :param recon_dict:      dictionary for reconstruction parameters.
        :param pscale:          projection scale factor
        :param logfile:         log file (default: examples/scanner.log)
        -----------------------------------------------------------------------
        """

        if geometry != 'parallel':
            raise ValueError(f"Unsupported scanner geometry '{geometry}': "
                             f"only 'parallel' is implemented")
        if recon != 'fbp':
            raise ValueError(f"Unsupported reconstruction '{recon}': "
                             f"only 'fbp' is implemented")

        logfile = os.path.join(EXAMPLE_DIR, 'scanner.log') if logfile is None \
                  else logfile

        self.logger = get_logger('SCANNER', logfile)

        self.geom = geometry
        self.recon = recon
        self.scan = scan
        self.pscale = pscale

        self.machine_geometry = default_machine_geometry.copy() \
            if machine_dict is None else machine_dict.copy()
        self.recon_params = default_recon_params.copy() \
            if recon_dict is None else recon_dict.copy()

        self.set_recon_geometry = self._set_parallel_beam_geometry
        self.run_fwd_projector  = self._run_parallel_beam_fp
        self.reconstruct_data   = self._run_fbp_parallel_beam
    # -------------------------------------------------------------------------

    def voxel_size_mm(self):
        """
        -----------------------------------------------------------------------
        In-plane size (mm) of a voxel of the image volume: the gantry
        diameter is the field of view and spans the image.
        -----------------------------------------------------------------------
        """
        return self.machine_geometry['gantry_diameter'] \
               / self.recon_params['image_dims'][0]
    # -------------------------------------------------------------------------

    def _set_parallel_beam_geometry(self):
        """
        -----------------------------------------------------------------------
        Set up parallel beam geometry for generating set of 2D projections for
        a 3D volume

        :return:
        -----------------------------------------------------------------------
        """

        # Tell ASTRA which GPU to use so it can query available memory
        # instead of defaulting to 1 GB.  Must be called before any
        # ASTRA GPU operation.
        try:
            astra.set_gpu_index(0)
        except Exception:
            pass

        g = {}
        g['n_views']        = self.recon_params['n_views']
        g['image_dims']     = self.recon_params['image_dims']
        g['view_range']     = self.recon_params['view_range']
        g['fov']            = self.machine_geometry['gantry_diameter']
        view_range          = self.recon_params['view_range']

        theta               = linspace(- view_range/2,
                                         view_range/2,
                                       g['n_views'],
                                       endpoint=False)[::-1]
        g['angles'] = deg2rad(mod(theta, 360))

        self.recon_geometry = g.copy()
        self.proj_geom = astra.create_proj_geom('parallel3d',
                                                self.machine_geometry['det_spacing_y'],
                                                self.machine_geometry['det_spacing_x'],
                                                self.machine_geometry['det_row_count'],
                                                self.machine_geometry['det_col_count'],
                                                self.recon_geometry['angles']
                                                )

        # Generate Ram-Lak (ramp) filter sized to the actual detector column
        # count.  The filter is a symmetric V-shaped ramp in frequency domain:
        #   |freq_bin| / (N/2), peaking at 1.0 at Nyquist (bin N/2).
        # This matches the original ramlak.mat shipped with DEBISim.
        # Shape: (n_det, n_views) — matching the original .mat format.
        n_det = self.machine_geometry['det_col_count']
        n_views = self.recon_geometry['n_views']
        half = n_det // 2
        # Frequency-domain ramp filter |ω|, symmetric, length = n_det.
        if n_det <= 1:
            ramlak_1d = np.zeros(1, dtype=np.float64)
        elif n_det % 2 == 0:
            # Even: [0, 1/half, ..., 1, ..., 2/half, 1/half]  length = 2*half = n_det
            ramlak_1d = np.concatenate([
                np.arange(0, half + 1, dtype=np.float64),
                np.arange(half - 1, 0, -1, dtype=np.float64)
            ]) / half
        else:
            # Odd: [0, 1/half, ..., 1, ..., 1/half]  length = 2*half + 1 = n_det
            ramlak_1d = np.concatenate([
                np.arange(0, half + 1, dtype=np.float64),
                np.arange(half, 0, -1, dtype=np.float64)
            ]) / half
        # Tile to (n_det, n_views) — all views use the same filter
        self.ramlak = np.tile(
            ramlak_1d[:, np.newaxis], (1, n_views)
        ).astype(complex)
    # -------------------------------------------------------------------------

    def _make_vol_geom_3d(self, im_y, im_x, n_slices):
        """Create a 3D vol_geom whose physical extents match the proj_geom.

        ASTRA's default vol_geom uses unit=1.0 voxel spacing, but our
        proj_geom uses physical det_spacing (mm).  When pixel_size_mm != 1,
        this asymmetry causes the volume to cover only a fraction of the
        detector FOV — projections from off-center voxels land at the
        wrong det_row, and back-projections place objects at the wrong
        Z position.

        This helper sets explicit physical bounds so vol voxels are sized
        det_spacing_y x det_spacing_y x det_spacing_x mm — matching the
        in-plane and slice pitch of the detector.

        Parameters mirror ``astra.create_vol_geom`` count args:
            im_y     = Y_count (rows)
            im_x     = X_count (cols)
            n_slices = Z_count
        """
        ds_xy = float(self.machine_geometry['det_spacing_y'])  # in-plane pitch
        ds_z = float(self.machine_geometry['det_spacing_x'])   # slice pitch
        hx = im_x * ds_xy / 2.0
        hy = im_y * ds_xy / 2.0
        hz = n_slices * ds_z / 2.0
        return astra.create_vol_geom(
            im_y, im_x, n_slices,
            -hx, hx, -hy, hy, -hz, hz,
        )

    def _make_vol_geom_2d(self, im_y, im_x):
        """2D analogue of _make_vol_geom_3d — for the per-slice FBP path."""
        ds_xy = float(self.machine_geometry['det_spacing_y'])
        hx = im_x * ds_xy / 2.0
        hy = im_y * ds_xy / 2.0
        return astra.create_vol_geom(im_y, im_x, -hx, hx, -hy, hy)

    def _run_parallel_beam_fp(self, vol_data, verbose=False):
        """
        -----------------------------------------------------------------------
        Forward the input 3D volume to create X-ray projection data for the
        scanner. (3D Parallel Beam CT)

        :param vol_data:        3D volumetric image to be projected
                                (dim.: gantry_diameter x gantry_diametry x
                                 no_of_slices)
        :param verbose:         Set to True to print results on the terminal
        :return:                projection data
                                (dim.: n_rows x n_cols x (n_views*n_rot))
        -----------------------------------------------------------------------
        """
        # NOTE: astra.set_gpu_index() is called once before the energy loop
        # in debisim_pipeline.py — NOT here, to avoid resetting ASTRA's GPU
        # state on every projection call.

        # Run forward projection on a 3D volume
        assert self.proj_geom['type'] == 'parallel3d'

        # vol_geom must be created from the ORIGINAL (H, W, D) shape.
        # ASTRA's data ordering is (D, H, W) after transpose.
        orig_shape = vol_data.shape
        vol_data = transpose(vol_data, (2, 0, 1))

        if verbose:
            self.logger.info(f"Volume data has shape {vol_data.shape}")

        # Reuse ASTRA geometry objects across calls when the volume shape
        # hasn't changed — avoids expensive GPU alloc/free per keV step.
        if (not hasattr(self, '_astra_cache') or
                self._astra_cache.get('orig_shape') != orig_shape):
            # First call or shape changed — create new ASTRA objects
            if hasattr(self, '_astra_cache'):
                astra.data3d.delete(self._astra_cache['vol_id'])
                astra.data3d.delete(self._astra_cache['proj_id'])
                astra.algorithm.delete(self._astra_cache['alg_id'])

            # Use physically-correct vol_geom (voxels sized det_spacing)
            # so a phantom voxel at index z lands at det_row z in the sino.
            vol_geom = self._make_vol_geom_3d(
                orig_shape[0], orig_shape[1], orig_shape[2])
            vol_id = astra.data3d.create('-vol', vol_geom, data=vol_data)
            proj_id = astra.data3d.create('-sino', self.proj_geom)

            cfg = astra.astra_dict('FP3D_CUDA')
            cfg['VolumeDataId'] = vol_id
            cfg['ProjectionDataId'] = proj_id
            alg_id = astra.algorithm.create(cfg)

            self._astra_cache = dict(
                orig_shape=orig_shape,
                vol_geom=vol_geom,
                vol_id=vol_id,
                proj_id=proj_id,
                alg_id=alg_id,
            )
        else:
            # Same shape — just update the volume data in place
            astra.data3d.store(self._astra_cache['vol_id'], vol_data)

        # Run the forward projection
        astra.algorithm.run(self._astra_cache['alg_id'])
        proj_data = astra.data3d.get(self._astra_cache['proj_id'])

        if verbose:
            self.logger.info(f"Projection has shape {proj_data.shape}")

        return proj_data

    def cleanup_astra_cache(self):
        """Free cached ASTRA GPU objects (call between spectra or at end)."""
        if hasattr(self, '_astra_cache'):
            astra.data3d.delete(self._astra_cache['vol_id'])
            astra.data3d.delete(self._astra_cache['proj_id'])
            astra.algorithm.delete(self._astra_cache['alg_id'])
            del self._astra_cache
        if hasattr(self, '_astra_gpu_projector_id'):
            astra.projector.delete(self._astra_gpu_projector_id)
            del self._astra_gpu_projector_id
        if hasattr(self, '_astra_bp3d_projector_id'):
            astra.projector.delete(self._astra_bp3d_projector_id)
            del self._astra_bp3d_projector_id
    # -------------------------------------------------------------------------

    def _run_fbp_parallel_beam_gpu_direct(self, sino):
        """GPU-direct parallel-beam FBP: ramp filter on GPU + direct_BP3D.

        Replaces the slice-by-slice 2D FBP_CUDA loop (n_rows separate
        CPU<->GPU round-trips) with:
          1. one CPU->GPU transfer of the full 3D sinogram
          2. one batched torch FFT ramp filter across all rows
          3. one direct_BP3D call via GPULink for all rows at once
          4. one GPU->CPU transfer of the reconstructed volume

        Numerical match against ASTRA FBP_CUDA: ~0.2% on a 32x32 test
        phantom (calibration confirmed against w.reconstruct).

        :param sino:  numpy array shape (det_cols, det_rows, n_views)
                      (same input layout as _run_fbp_parallel_beam 3D path)
        :return:      numpy array shape (n_rows, im_x, im_y), matching
                      the legacy _run_fbp_parallel_beam output
        """
        # ASTRA layout: (det_rows, n_views, det_cols)
        sino = transpose(sino, (1, 2, 0))
        det_rows = self.machine_geometry['det_row_count']
        n_views = self.recon_params['n_views']
        det_cols = self.machine_geometry['det_col_count']
        assert sino.shape == (det_rows, n_views, det_cols), \
            f"Sino shape {sino.shape} != expected " \
            f"({det_rows}, {n_views}, {det_cols})"

        im_dims = self.recon_geometry['image_dims']
        im_x, im_y = im_dims[0], im_dims[1]

        # Lazily allocate the parallel3d cuda3d projector once (reused
        # across all 4 recon calls per bag: LAC1, LAC2, Compton, PE).
        # Use physically-correct vol_geom (voxels sized det_spacing) so
        # the recon places objects at the same coords as the input phantom.
        if (not hasattr(self, '_astra_bp3d_projector_id') or
                self._astra_bp3d_vol_shape != (det_rows, im_x, im_y)):
            if hasattr(self, '_astra_bp3d_projector_id'):
                astra.projector.delete(self._astra_bp3d_projector_id)
            vol_geom = self._make_vol_geom_3d(im_x, im_y, det_rows)
            self._astra_bp3d_projector_id = astra.create_projector(
                'cuda3d', self.proj_geom, vol_geom)
            self._astra_bp3d_vol_shape = (det_rows, im_x, im_y)

        # Single CPU -> GPU copy of the full sinogram
        sino_gpu = torch.from_numpy(
            np.ascontiguousarray(sino, dtype=np.float32)).cuda()

        # Batched Ram-Lak filter across all (det_rows * n_views) projections
        # at once.  Pad detector axis to next power of 2 (>= 2*det_cols)
        # to avoid wrap-around in the cyclic convolution.
        n_pad = 1
        while n_pad < 2 * det_cols:
            n_pad *= 2
        sino_padded = torch.nn.functional.pad(
            sino_gpu, (0, n_pad - det_cols))
        fft = torch.fft.fft(sino_padded, dim=-1)
        freqs = torch.fft.fftfreq(n_pad, device=sino_gpu.device).abs()
        fft.mul_(freqs)
        filtered = torch.fft.ifft(fft, dim=-1).real[..., :det_cols]
        # FBP normalization (calibrated against ASTRA's 2D FBP_CUDA with
        # the same physically-sized vol_geom — produces LAC values that
        # are invariant to pixel_size_mm):
        #   pi / n_views              — angle integration step (dθ = π/N)
        #   / det_spacing²            — direct_BP3D output scales as px²
        #                               with physical vol_geom voxels (one
        #                               px from the forward projection's
        #                               path-length contribution; the
        #                               second from BP voxel size).
        det_spacing = float(self.machine_geometry['det_spacing_y'])
        filtered.mul_(np.pi / (n_views * det_spacing * det_spacing))
        del sino_gpu, sino_padded, fft, freqs

        # Pre-allocate output volume on GPU.  ASTRA parallel3d backprojects
        # into shape (det_rows, im_x, im_y).
        vol_gpu = torch.zeros((det_rows, im_x, im_y),
                              dtype=torch.float32, device=filtered.device)
        vol_gpu = vol_gpu.contiguous()
        filtered = filtered.contiguous()

        # Wrap tensors as ASTRA GPULinks — zero-copy
        sl_d, sl_v, sl_c = filtered.shape
        sino_link = astra.data3d.GPULink(
            filtered.data_ptr(), sl_c, sl_v, sl_d, 4 * sl_c)
        vd, vh, vw = vol_gpu.shape
        vol_link = astra.data3d.GPULink(
            vol_gpu.data_ptr(), vw, vh, vd, 4 * vw)

        # Single backprojection call covering all slices
        astra.experimental.direct_BP3D(
            self._astra_bp3d_projector_id, vol_link, sino_link)

        del filtered

        # Match the legacy output shape: (n_rows, im_x, im_y)
        rec = vol_gpu.cpu().numpy()
        del vol_gpu
        torch.cuda.empty_cache()
        return rec
    # -------------------------------------------------------------------------

    def run_fwd_projector_gpu_direct(self, vol_tensor, proj_tensor):
        """Forward project a torch CUDA tensor directly via ASTRA GPULink.

        Eliminates the CPU↔GPU round-trip:
          - vol_tensor:  torch CUDA float32 tensor, shape (D, H, W) contiguous
          - proj_tensor: torch CUDA float32 tensor, shape (det_rows, n_views,
                         det_cols) contiguous — written in place

        Only parallel3d geometry is supported by this fast path; callers
        must check ``self.proj_geom['type'] == 'parallel3d'`` first.

        ASTRA uses CUDA pointer linking, so no data transfer occurs.
        """
        assert self.proj_geom['type'] == 'parallel3d', \
            "GPU-direct path only supports parallel3d geometry"
        assert vol_tensor.is_cuda and proj_tensor.is_cuda, \
            "Both tensors must be CUDA"
        assert vol_tensor.dtype == torch.float32 and \
               proj_tensor.dtype == torch.float32, \
            "ASTRA requires float32"
        assert vol_tensor.is_contiguous() and proj_tensor.is_contiguous(), \
            "Tensors must be contiguous for GPULink"

        # Lazily create the cuda3d projector once per scanner geometry
        if not hasattr(self, '_astra_gpu_projector_id') or \
                self._astra_gpu_vol_shape != tuple(vol_tensor.shape):
            if hasattr(self, '_astra_gpu_projector_id'):
                astra.projector.delete(self._astra_gpu_projector_id)

            # vol_tensor is (D, H, W); astra.create_vol_geom takes (Y, X, Z)
            # but for our parallel beam the order matches H, W, D.
            # Use physically-correct bounds so projection coordinates align.
            d, h, w = vol_tensor.shape
            vol_geom = self._make_vol_geom_3d(h, w, d)
            self._astra_gpu_projector_id = astra.create_projector(
                'cuda3d', self.proj_geom, vol_geom)
            self._astra_gpu_vol_shape = tuple(vol_tensor.shape)

        # Wrap torch tensors as ASTRA GPULinks.  pitch = sizeof(float) * x
        # for contiguous arrays where x is the fastest-changing dim.
        vd, vh, vw = vol_tensor.shape
        vol_link = astra.data3d.GPULink(
            vol_tensor.data_ptr(), vw, vh, vd, 4 * vw)

        pd, pv, pc = proj_tensor.shape  # (det_rows, n_views, det_cols)
        proj_link = astra.data3d.GPULink(
            proj_tensor.data_ptr(), pc, pv, pd, 4 * pc)

        astra.experimental.direct_FP3D(
            self._astra_gpu_projector_id, vol_link, proj_link)
    # -------------------------------------------------------------------------

    def _run_fbp_parallel_beam(self, sino, verbose=False):
        """
        -----------------------------------------------------------------------
        Run FBP algorithm to reconstruct volume from  projection data for parallel
        beam geometry.

        :param sino:        Projection data. Shape (det_cols, det_rows,
                            n_views), or (n_views, det_cols) for one slice
        :return:            reconstruction, shape (det_rows, im_x, im_y), or
                            (im_x, im_y) for one slice
        -----------------------------------------------------------------------
        """
        self.logger.info("\n\nRunning parallel beam FBP...")

        # Ensure ASTRA uses the full GPU memory (once per process)
        if not getattr(self, '_astra_gpu_set', False):
            try:
                import torch as _t
                if _t.cuda.is_available():
                    _free, _total = _t.cuda.mem_get_info(0)
                    astra.set_gpu_index(0, memory=int(_free * 0.9))
                else:
                    astra.set_gpu_index(0)
                self._astra_gpu_set = True
            except Exception:
                try:
                    astra.set_gpu_index(0)
                    self._astra_gpu_set = True
                except Exception:
                    pass

        self.logger.info(f"Input sinogram shape is {sino.shape}")
        t0 = time.time()

        if len(sino.shape)==2:
            if verbose: self.logger.info("Starting reconstruction...")
            self.proj_geom2d = astra.create_proj_geom('parallel',
                                                    self.machine_geometry['det_spacing_y'],
                                                    self.machine_geometry['det_col_count'],
                                                    self.recon_geometry['angles']
                                                    )

            im_geom = self._make_vol_geom_2d(
                self.recon_geometry['image_dims'][0],
                self.recon_geometry['image_dims'][1])
            self.proj2d_id = astra.create_projector('cuda', self.proj_geom2d, im_geom)
            self.w_2d = astra.OpTomo(self.proj2d_id)

            # ASTRA's 2D volumes are indexed top-down along the first image
            # axis, its 3D volumes (used for forward projection) bottom-up.
            rec = np.ascontiguousarray(
                self.w_2d.reconstruct('FBP_CUDA', sino)[::-1])
            if verbose: self.logger.info("Reconstruction took %.2fs" % (time.time() - t0))

            del self.proj2d_id, self.w_2d
            torch.cuda.empty_cache()

        elif len(sino.shape)==3:

            # Fast path: GPU-direct FBP via torch FFT + direct_BP3D.
            # Eliminates the n_rows-iteration slice loop and its
            # CPU<->GPU round-trip per slice.  Uses physically-correct
            # vol_geom (via _make_vol_geom_3d) so output orientation
            # matches the 2D per-slice path.
            if torch.cuda.is_available():
                rec = self._run_fbp_parallel_beam_gpu_direct(sino)
                self.logger.info(
                    f"Result info:, {rec.max()}, {rec.min()}, {rec.shape}")
                self.logger.info("Reconstruction took %.2fs"
                                 % (time.time() - t0))
                return rec

            # Legacy CPU/per-slice fallback (preserved for non-CUDA hosts)
            # Input sino shape after run_fwd_model's moveaxis:
            #   (det_cols, det_rows, n_views)
            # Reorder to (det_rows, n_views, det_cols) for filtering + ASTRA
            sino = transpose(sino, (1, 2, 0))
            assert sino.shape == (self.machine_geometry['det_row_count'],
                                  self.recon_params['n_views'],
                                  self.machine_geometry['det_col_count']), \
                f"Sinogram shape {sino.shape} != expected " \
                f"({self.machine_geometry['det_row_count']}, " \
                f"{self.recon_params['n_views']}, " \
                f"{self.machine_geometry['det_col_count']})"

            # Reconstruct slice-by-slice using ASTRA's built-in FBP_CUDA
            # which correctly applies Ram-Lak filtering + backprojection.
            # sino shape: (det_rows, n_views, det_cols)
            n_rows = sino.shape[0]
            im_dims = self.recon_geometry['image_dims']

            rec = np.zeros((im_dims[0], im_dims[1], n_rows),
                           dtype=np.float32)

            proj_geom2d = astra.create_proj_geom(
                'parallel',
                self.machine_geometry['det_spacing_y'],
                self.machine_geometry['det_col_count'],
                self.recon_geometry['angles']
            )
            im_geom = self._make_vol_geom_2d(im_dims[0], im_dims[1])

            self.logger.info(
                f"Starting slice-by-slice FBP: {n_rows} slices, "
                f"image {im_dims[0]}x{im_dims[1]} ...")
            t0 = time.time()

            # Create projector once and reuse across all slices
            proj_id = astra.create_projector('cuda', proj_geom2d, im_geom)
            w = astra.OpTomo(proj_id)

            for row in range(n_rows):
                sino_2d = sino[row, :, :]  # (n_views, det_cols)
                # [::-1]: 2D vs 3D ASTRA volume convention (see 2D path)
                rec[:, :, row] = w.reconstruct('FBP_CUDA', sino_2d)[::-1]

            astra.projector.delete(proj_id)

            # Transpose to match expected output: (n_rows, im_x, im_y)
            rec = np.moveaxis(rec, -1, 0)

            if verbose: self.logger.info("Reconstruction took %.2fs" % (time.time() - t0))
            torch.cuda.empty_cache()

        else:
            self.logger.info("No Idea what you have fed as input! Sino Shape: ", sino.shape)
            raise IOError

        self.logger.info(f"Result info:, {rec.max()}, {rec.min()}, {rec.shape}")
        self.logger.info("Reconstruction took %.2fs" % (time.time() - t0))

        return rec
    # -------------------------------------------------------------------------


def create_parallel_scanner(gantry_diameter_mm=512,
                            pixel_size_mm=1.0,
                            n_slices=350,
                            n_views=720,
                            view_range=180.0,
                            pscale=1.0):
    """
    ---------------------------------------------------------------------------
    Factory function to create a parallel-beam scanner from physical
    dimensions.  Derives all dependent parameters (image_dims, det_spacing,
    det_col_count) from the two primary inputs.

    :param gantry_diameter_mm:  physical diameter of the scanning FOV in mm
    :param pixel_size_mm:       reconstructed pixel size in mm
    :param n_slices:            number of slices (z-extent of recon volume)
    :param n_views:             number of projection views over view_range
    :param view_range:          angular range in degrees (180 for parallel)
    :param pscale:              projection scale factor (default 1.0)
    :return:                    configured ScannerTemplate instance
    ---------------------------------------------------------------------------
    """
    import math

    n_pixels = int(math.ceil(gantry_diameter_mm / pixel_size_mm))
    # det_spacing_y determines img_scale via 1/det_spacing_y
    # For the recon pixel to equal pixel_size_mm:
    #   recon_pixel = gantry_diameter / n_pixels = pixel_size_mm
    #   det_spacing_y is the physical detector element pitch — for parallel
    #   beam it equals the recon pixel size.
    det_spacing_y = pixel_size_mm
    det_col_count = n_pixels

    machine_dict = dict(
        scanner_name='parallel_custom',
        gantry_diameter=gantry_diameter_mm,
        det_spacing_y=det_spacing_y,
        det_spacing_x=pixel_size_mm,     # axial spacing = pixel size
        det_col_count=det_col_count,
        det_row_count=n_slices,
    )

    recon_dict = dict(
        n_views=n_views,
        view_range=view_range,
        slice_thickness=pixel_size_mm,
        image_dims=(n_pixels, n_pixels, n_slices),
        # Ram-Lak filter is generated dynamically in set_recon_geometry()
        # based on det_col_count — no static file needed.
        ramlak=None,
        # ASTRA's FBP_CUDA returns values in correct LAC units
        # regardless of det_spacing_y, so no additional scaling is
        # needed.  (The upstream img_scale=1/det_spacing_y was a
        # compensation for the manual Ram-Lak + BP3D path which
        # produced values scaled by det_spacing_y.)
        img_scale=1.0,
        # mu_w=None forces the pipeline to compute water LAC from the
        # actual X-ray spectra instead of using stale hardcoded values.
        mu_w=None,
    )

    scanner = ScannerTemplate(
        geometry='parallel',
        scan='circular',
        machine_dict=machine_dict,
        recon='fbp',
        recon_dict=recon_dict,
        pscale=pscale,
    )
    scanner.set_recon_geometry()

    print(f"Scanner created: FOV={gantry_diameter_mm}mm, "
          f"pixel={pixel_size_mm}mm, "
          f"image={n_pixels}x{n_pixels}x{n_slices}, "
          f"det_cols={det_col_count}")

    return scanner
