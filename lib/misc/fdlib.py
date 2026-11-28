#!/usr/bin/env python

# ------------------------------------------------------------------------------
"""
fdlib: Module containing functions useful for transforming and reconstructing
       ct data as well as for analyzing reconstructions/ projections.
"""
# ------------------------------------------------------------------------------

__author__      = "Ankit Manerikar"
__copyright__   = "Copyright (C) 2020, Robot Vision Lab"
__date__        = "12th January, 2021"
__credits__     = ["Ankit Manerikar", "Fangda Li"]
__license__     = "Public Domain"
__version__     = "2.0.0"
__maintainer__  = ["Ankit Manerikar", "Fangda Li"]
__email__       = ["amanerik@purdue.edu", "li1208@purdue.edu"]
__status__      = "Prototype"
# ------------------------------------------------------------------------------



import numpy as np
from numpy import linspace, repeat

from skimage.transform import _warps

import astra


def radon_transpose(sino, img_shp, sino_shp, circle):
    """-------------------------------------------------------------------------
    Desc.:  Matrix-free implementation for the R^t.dot(v) operation.
    Args.:  sino        - flattened sinogram vector
            sino_shp    - (nbins, nangs)
            img_shp     - (width, height)
            circle      - same as the circle argument in radon()
    Returns:out         - flattened image vector
    -------------------------------------------------------------------------"""
    width = img_shp[0]
    nangs = sino_shp[1]
    theta = linspace(0., 180.0, nangs, endpoint=False)
    sino = sino.reshape(sino_shp)
    # Output is basically the dense Rinv matrix
    out = np.zeros(img_shp, dtype=np.float32)
    # Initialize the padded image (sqrt(2) times bigger than original image)
    diagonal = np.sqrt(2) * max(img_shp)
    pad = [int(np.ceil(diagonal - s)) for s in img_shp]
    new_center = [(s + p) // 2 for s, p in zip(img_shp, pad)]
    old_center = [s // 2 for s in img_shp]
    pad_before = [nc - oc for oc, nc in zip(old_center, new_center)]
    pad_width = [(pb, p - pb) for pb, p in zip(pad_before, pad)]
    padded_image = np.pad(np.zeros(img_shp), pad_width, mode='constant',
                          constant_values=0)
    # Rotate back image
    # pdd_shp = padded_image.shape
    center = padded_image.shape[0] // 2

    shift0 = np.array([[1, 0, -center],
                       [0, 1, -center],
                       [0, 0, 1]])
    shift1 = np.array([[1, 0, center],
                       [0, 1, center],
                       [0, 0, 1]])

    # build a rotation matrix around the center pixel
    def build_rotation(theta):
        T = np.deg2rad(theta)
        R = np.array([[np.cos(T), np.sin(T), 0],
                      [-np.sin(T), np.cos(T), 0],
                      [0, 0, 1]])
        return shift1.dot(R).dot(shift0)

    hw = width // 2
    for i in range(nangs):
        # Smear back the projection vector for every angle
        ang = -theta[i]
        prj = sino[:, i].reshape(1, -1)
        rotated = repeat(prj, padded_image.shape[0], axis=0)
        rotated = _warps._warp_fast(rotated, build_rotation(ang))
        # Convert back to size of an unpadded image
        if circle:
            out += rotated[new_center[0] - hw: new_center[0] + hw, :]
        else:
            out += rotated[new_center[0] - hw: new_center[0] + hw,
                   new_center[1] - hw: new_center[1] + hw]
    return out.flatten()


class wrapped_astra_projector(object):
    """-------------------------------------------------------------------------
        Desc.:      Wrapper class for using Astra projector as a linear operator
        Args.:      -
        Return:     -
    -------------------------------------------------------------------------"""

    def __init__(self, proj_type, proj_geom, vol_geom):
        self.proj_geom = proj_geom
        self.vol_geom = vol_geom
        self.proj_id = astra.create_projector(proj_type, proj_geom, vol_geom)
        self.shape = (
            proj_geom['DetectorCount'] * len(proj_geom['ProjectionAngles']),
            vol_geom['GridColCount'] * vol_geom['GridRowCount'])
        self.dtype = float

    def matvec(self, v):
        sid, s = astra.create_sino(np.reshape(v, (
            self.vol_geom['GridRowCount'], self.vol_geom['GridColCount'])),
                                   self.proj_id)
        astra.data2d.delete(sid)
        return s.transpose().ravel()

    def rmatvec(self, v):
        v = np.reshape(v, (self.proj_geom['DetectorCount'], len(
            self.proj_geom['ProjectionAngles']),)).transpose()
        bid, b = astra.create_backprojection(v, self.proj_id)
        astra.data2d.delete(bid)
        return b.ravel()