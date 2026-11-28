"""
Reference checks of the material database in include/mu/.

Reference values: NIST "X-Ray Mass Attenuation Coefficients" (Hubbell and
Seltzer, NISTIR 5632), Table 2 (densities) and Table 4 (mu/rho).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

SPECTRA_DIR = os.path.join(os.path.dirname(__file__), '..', 'include', 'spectra')

# material: (density g/cm^3, mu/rho in cm^2/g at 20, 60 and 100 keV)
NIST = {
    'water':        (1.000,    (0.8096, 0.2059, 0.1707)),
    'bone':         (1.920,    (4.001,  0.3148, 0.1855)),
    'pyrex':        (2.230,    (2.297,  0.2417, 0.1657)),
    'pvc':          (1.406,    (4.578,  0.3325, 0.1887)),
    'teflon':       (2.250,    (0.9667, 0.1880, 0.1500)),
    'acrylic':      (1.190,    (0.5714, 0.1924, 0.1641)),
    'polyester':    (1.380,    (0.5798, 0.1868, 0.1586)),
    'bakelite':     (1.250,    (0.5089, 0.1866, 0.1602)),
    'polyethylene': (0.930,    (0.4315, 0.1970, 0.1719)),
    'polystyrene':  (1.060,    (0.4363, 0.1870, 0.1624)),
    'air':          (1.205e-3, (0.7779, 0.1875, 0.1541)),
}


@pytest.fixture(scope='module')
def mu():
    from lib.forward_model.mu_database_handler import MuDatabaseHandler
    return MuDatabaseHandler()


def _materials(mu):
    return {**mu.compound, **mu.target}


class TestAgainstNIST:

    @pytest.mark.parametrize('name', sorted(NIST))
    def test_mass_attenuation(self, mu, name):
        curve = mu.material(name, 'mu')
        measured = [curve[kev - 10] for kev in (20, 60, 100)]
        np.testing.assert_allclose(measured, NIST[name][1], rtol=2e-3)

    @pytest.mark.parametrize('name', sorted(NIST))
    def test_density(self, mu, name):
        assert mu.material(name, 'density') == pytest.approx(NIST[name][0])


class TestCurves:

    def test_every_curve_covers_10_to_160_kev(self, mu):
        short = {name: len(mat['mu']) for name, mat in _materials(mu).items()
                 if len(mat['mu']) != 151}
        assert not short

    def test_no_two_materials_share_a_curve(self, mu):
        """Guards against placeholder curves copied between materials."""
        names = sorted(_materials(mu))
        curves = [_materials(mu)[name]['mu'] for name in names]
        duplicates = [(a, b) for i, a in enumerate(names)
                      for j, b in enumerate(names[i + 1:], i + 1)
                      if np.array_equal(curves[i], curves[j])]
        assert not duplicates

    def test_saline_density_and_attenuation_rise_with_concentration(self, mu):
        codes = ['035', '050', '060', '070', '080', '090', '100', '110',
                 '120', '130', '140', '150']
        density = [mu.material('saline' + c, 'density') for c in codes]
        mu_60 = [mu.material('saline' + c, 'mu')[50] for c in codes]
        assert np.all(np.diff(density) > 0)
        assert np.all(np.diff(mu_60) > 0)
        # 10 % NaCl by weight at 20 degC (CRC Handbook)
        assert mu.material('saline100', 'density') == pytest.approx(1.0707)


class TestMaterialCreation:

    def test_mixture_uses_ideal_mixing_density(self, mu, monkeypatch):
        """Component volumes add: 50/50 by weight of 1.0 and 2.0 g/cm^3
        gives 1/(0.5/1 + 0.5/2) = 1.333, not the weighted mean 1.5."""
        created = {}
        monkeypatch.setattr(
            mu, '_create_material',
            lambda kind, name, weights, density: created.update(
                weights=weights, density=density))

        mu.create_mixture_mu('probe', [('H2O', 0.5, 1.0), ('NaCl', 0.5, 2.0)])

        assert created['density'] == pytest.approx(4.0 / 3.0)
        assert sum(created['weights'].values()) == pytest.approx(1.0)

    def test_formula_weight_fractions(self, mu):
        weights = mu.weight_fractions('H2O')
        assert weights['H'] == pytest.approx(0.1119, abs=2e-4)
        assert weights['O'] == pytest.approx(0.8881, abs=2e-4)

    def test_unparsable_formula_is_rejected(self):
        from lib.forward_model.mu_database_handler import parse_formula
        with pytest.raises(ValueError):
            parse_formula('Ca5(PO4)3OH')


class TestEffectiveAtomicNumber:
    """The Z_eff recovered from a Compton/PE decomposition and the ground
    truth Z_eff of the database are the same quantity."""

    @staticmethod
    def _ideal_decomposition(mass_atten):
        """Compton and PE coefficients that reproduce the detected (energy
        weighted) attenuation of a thin sample at 160 and 80 kVp."""
        from lib.misc.ctlib import klein_nishina, photoelectric
        basis, measured = [], []
        for fname in ('airport_spectrum_160kV.txt', 'airport_spectrum_80kV.txt'):
            kev, photons = np.loadtxt(os.path.join(SPECTRA_DIR, fname)).T
            w = photons * kev / np.sum(photons * kev)
            basis.append([np.sum(w * klein_nishina(kev)),
                          np.sum(w * photoelectric(kev))])
            measured.append(np.sum(w * mass_atten[kev.astype(int) - 10]))
        compton, pe = np.linalg.solve(np.array(basis), np.array(measured))
        return pe, compton

    @pytest.mark.parametrize('symbol', ['C', 'O', 'Al', 'Ca'])
    def test_elements_decompose_to_their_atomic_number(self, mu, symbol):
        from lib.misc.ctlib import effective_atomic_number
        pe, compton = self._ideal_decomposition(mu.element[symbol]['mu'])
        assert effective_atomic_number(pe, compton) == pytest.approx(
            mu.element[symbol]['z'], rel=0.03)

    @pytest.mark.parametrize('name', ['water', 'acrylic', 'pvc', 'bone',
                                      'pyrex', 'salt'])
    def test_decomposed_zeff_matches_ground_truth(self, mu, name):
        from lib.misc.ctlib import effective_atomic_number
        pe, compton = self._ideal_decomposition(mu.material(name, 'mu'))
        assert effective_atomic_number(pe, compton) == pytest.approx(
            mu.material(name, 'z'), rel=0.015)

    def test_zeff_of_an_element_is_its_atomic_number(self, mu):
        assert mu.effective_z({'Fe': 1.0}) == pytest.approx(26.0)
