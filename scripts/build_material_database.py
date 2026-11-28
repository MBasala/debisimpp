#!/usr/bin/env python

# -----------------------------------------------------------------------------
"""build_material_database.py: Rebuild the compound and target materials in
                               include/mu/ from reference compositions.

Mass attenuation curves are the elemental XCOM curves in include/mu/elements/
summed by weight fraction (the mixture rule). Built this way, the materials
tabulated by NIST agree with the NIST compound tables [NIST] to better than
0.1 % between 10 and 150 keV.

Sources of the compositions and densities below:

[NIST]   Hubbell and Seltzer, "X-Ray Mass Attenuation Coefficients"
         (NISTIR 5632), Table 2; tissue compositions from ICRU Report 44.
         https://physics.nist.gov/PhysRefData/XrayMassCoef/tab2.html
[ESTAR]  NIST ESTAR material composition database.
         https://physics.nist.gov/cgi-bin/Star/compos.pl
[CRC]    CRC Handbook of Chemistry and Physics, "Concentrative Properties
         of Aqueous Solutions" (sodium chloride, 20 degC).
[kept]   Not tabulated by NIST or ICRU; the value shipped with DEBISim is
         retained.

Usage (from the repository root):

    python scripts/build_material_database.py
"""
# -----------------------------------------------------------------------------

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.forward_model.mu_database_handler import MuDatabaseHandler

# name: (composition, density in g/cm^3)
# A composition is a chemical formula, or {element: fraction by weight}.
COMPOUNDS = {
    'air':          ({'C': 0.000124, 'N': 0.755268, 'O': 0.231781,
                      'Ar': 0.012827}, 1.205e-3),   # [NIST] dry, sea level
    'water':        ('H2O', 1.000),                 # [NIST]
    'acetal':       ('CH2O', 1.425),                # [ESTAR] polyoxymethylene
    'acrylic':      ('C5H8O2', 1.190),              # [NIST] PMMA
    'bakelite':     ({'H': 0.057444, 'C': 0.774589, 'O': 0.167968},
                     1.250),                        # [NIST]
    'bone':         ({'H': 0.034, 'C': 0.155, 'N': 0.042, 'O': 0.435,
                      'Na': 0.001, 'Mg': 0.002, 'P': 0.103, 'S': 0.003,
                      'Ca': 0.225}, 1.920),         # [NIST] cortical, ICRU-44
    'neoprene':     ('C4H5Cl', 1.230),              # [kept] polychloroprene
    'nylon6':       ('C6H11NO', 1.140),             # [ESTAR] nylon, type 6
    'polyester':    ('C10H8O4', 1.380),             # [NIST] PET (Mylar)
    'polyethylene': ('C2H4', 0.930),                # [NIST]
    'polystyrene':  ('C8H8', 1.060),                # [NIST]
    'pvc':          ('C2H3Cl', 1.406),              # [NIST]
    'pyrex':        ({'B': 0.040066, 'O': 0.539559, 'Na': 0.028191,
                      'Al': 0.011644, 'Si': 0.377220, 'K': 0.003321},
                     2.230),                        # [NIST] borosilicate glass
    'salt':         ('NaCl', 2.160),                # [kept]
    'teflon':       ('C2F4', 2.250),                # [NIST] PTFE
}

TARGETS = {
    'H2O2':         ('H2O2', 1.450),                # [kept]
    'ethanol':      ('C2H6O', 0.7893),              # [ESTAR] ethyl alcohol
    'rdx':          ('C3H6N6O6', 1.820),            # [kept]
    'tatp':         ('C9H18O6', 0.950),             # [kept] bulk density
    # alloy specifications, fractions by weight            [kept]
    '8cr13mov':     ({'Fe': 0.8505, 'Cr': 0.13, 'C': 0.008, 'Mo': 0.0015,
                      'V': 0.001, 'Mn': 0.004, 'Si': 0.005}, 7.750),
    '4150crmov':    ({'Fe': 0.9715, 'Cr': 0.0095, 'Mo': 0.002, 'V': 0.0008,
                      'C': 0.005, 'Mn': 0.0087, 'Si': 0.0025}, 7.850),
}

# name: ([(formula, fraction by weight, density), ...], density or None)
# None: ideal mixing of the component volumes.
MIXTURE_TARGETS = {
    'h2o2_30':      ([('H2O2', 0.30, 1.450), ('H2O', 0.70, 1.000)],
                     1.111),                        # [kept]
    'rdx_water':    ([('C3H6N6O6', 0.50, 1.820), ('H2O', 0.50, 1.000)],
                     None),
}

# salineNNN: NNN/10 % sodium chloride by weight in water; densities [CRC],
# interpolated linearly where the table has no entry (3.5, 11, 13, 15 %).
SALINE_DENSITY = {
    '035': 1.0232, '050': 1.0340, '060': 1.0413, '070': 1.0486,
    '080': 1.0559, '090': 1.0633, '100': 1.0707, '110': 1.0782,
    '120': 1.0857, '130': 1.0933, '140': 1.1008, '150': 1.1085,
}
for _code, _density in SALINE_DENSITY.items():
    _w = int(_code) / 1000.0
    MIXTURE_TARGETS['saline' + _code] = (
        [('NaCl', _w, None), ('H2O', 1.0 - _w, None)], _density)


def build():
    mu = MuDatabaseHandler()

    for is_target, materials in ((False, COMPOUNDS), (True, TARGETS)):
        for name, (composition, density) in materials.items():
            if isinstance(composition, str):
                composition = mu.weight_fractions(composition)
            mu.create_mixture_mu(
                name, [(symbol, w, None) for symbol, w in composition.items()],
                is_target=is_target, density=density)

    for name, (components, density) in MIXTURE_TARGETS.items():
        mu.create_mixture_mu(name, components, is_target=True,
                             density=density)

    for store in (mu.compound, mu.target):
        for name, mat in store.items():
            print('%-13s density %-9.6g Z_eff %7.4f' %
                  (name, mat['density'], mat['z']))


if __name__ == '__main__':
    build()
