"""Shared pytest configuration.

Tests marked ``gpu`` need a CUDA device: ASTRA's 3D projectors and FBP and
the torch code paths of the pipeline have no CPU implementation.  Tests
marked ``gpufit`` also need the native Gpufit library, which is built
separately (deps/gpufit/build_gpufit).  Both kinds are skipped automatically
when their requirement is missing.
"""

import os

import numpy as np
import pytest

from debisim2 import SPECTRA_DIR

# High / low energy spectra of the dual-energy setup the tests simulate
SPECTRUM_HIGH = os.path.join(SPECTRA_DIR, 'airport_spectrum_160kV.txt')
SPECTRUM_LOW = os.path.join(SPECTRA_DIR, 'airport_spectrum_80kV.txt')


def _cuda_available():
    try:
        import astra
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and astra.use_cuda()


def _gpufit_available():
    from debisim2.decomposer import cdm_decomposer
    return cdm_decomposer.gf is not None


def pytest_collection_modifyitems(config, items):
    missing = {}
    if not _cuda_available():
        missing['gpu'] = "requires a CUDA GPU"
    if not _gpufit_available():
        missing['gpufit'] = ("requires the native Gpufit library "
                             "(deps/gpufit/build_gpufit)")
    for item in items:
        for marker, reason in missing.items():
            if marker in item.keywords:
                item.add_marker(pytest.mark.skip(reason=reason))


def detected_spectrum(path):
    """Energies (keV) and normalised weights of an energy-integrating
    detector, S(E)*E, for a spectrum file."""
    kev, photons = np.loadtxt(path).T
    weights = photons * kev
    return kev, weights / weights.sum()


@pytest.fixture(scope='session')
def ideal_decomposition():
    """Function mapping an attenuation curve (10..160 keV, 1 keV steps) to
    the (pe, compton) coefficients an ideal dual-energy decomposition of a
    thin sample returns: the pair that reproduces the detected attenuation
    at both tube voltages."""
    from debisim2.misc.ctlib import klein_nishina, photoelectric

    def decompose(attenuation):
        basis, measured = [], []
        for path in (SPECTRUM_HIGH, SPECTRUM_LOW):
            kev, w = detected_spectrum(path)
            basis.append([np.sum(w * klein_nishina(kev)),
                          np.sum(w * photoelectric(kev))])
            measured.append(np.sum(w * attenuation[kev.astype(int) - 10]))
        compton, pe = np.linalg.solve(np.array(basis), np.array(measured))
        return pe, compton

    return decompose
