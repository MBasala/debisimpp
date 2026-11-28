"""Shared pytest configuration.

Tests marked ``gpu`` need a CUDA device: ASTRA's 3D projectors and FBP,
pygpufit and the torch code paths of the pipeline have no CPU implementation.
They are skipped automatically when no CUDA device is available.
"""

import os

import numpy as np
import pytest

SPECTRA_DIR = os.path.join(os.path.dirname(__file__), '..', 'include', 'spectra')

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


def pytest_collection_modifyitems(config, items):
    gpu_items = [item for item in items if 'gpu' in item.keywords]
    if not gpu_items or _cuda_available():
        return
    skip = pytest.mark.skip(reason="requires a CUDA GPU")
    for item in gpu_items:
        item.add_marker(skip)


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
    from lib.misc.ctlib import klein_nishina, photoelectric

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
