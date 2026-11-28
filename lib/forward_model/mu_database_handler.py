#!/usr/bin/env python

# ------------------------------------------------------------------------------
"""
mu_database_handler.py: Module to handle the NIST XCOM database for generating and
                      managing attenuation response data for elements, compounds
                      and target materials.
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
Module Description:

This module is responsible for handling the NIST XCOM database for generating 
and managing attenuation response data for elements, compounds and target 
materials. The attenuation curve in the CT simulation for DEBISim is derived 
from the NIST XCOM Photon Cross Sections Database [1] which is based on a 
FORTRAN script that handles the attenuation data. The modules performs two 
functions: (i) it acts as a Python wrapper for creating and managing the 
attenuation data obtained from the XCOM database, and (ii) single-/dual-energy 
CT coefficients from the response curves to be put to use in the simulation. 
Any material, with the knowledge of chemical formula can be conveniently 
created and used in the dataset generation script or in the Simulator GUI.

The Database Handler contains supports for:
(i)   Obtaining attenuation / CT coefficient data for atomic elements
(ii)  Creating  attenuation / CT coefficient data for compounds
(iii) Creating  attenuation / CT coefficient data for target materials
(iv)  Obtaining attenuation / CT coefficient data for compounds
(v)   Obtaining attenuation / CT coefficient data for target materials 

The CT coefficients used here are Compton coefficients, PE coefficients, 
Effective Atomic Number and Density. Upon selection of the forward projection 
model, the linear attenuation coefficient (LAC) and Hounsfeld values are also 
added to the list of coefficient values.

* Usage:

The main function of the MuDatabaseHandler() is to serve as a handle for 
accessing materials and their propoerties during simulation. The handleer 
can also be used to generate attenuation specified materials:

> --------------------------------------------------------------------------- >  
from mu_database_handler import *

mu_handle = MuDatabaseHandler()
print('Copper:', mu_handle.element['Cu'])
print('-'*20')
print('Water:',  mu_handle.compound['water'])

Output:

Copper:
{'compton': 910.4351012828125,
 'density': 8.95,
 'mu': array([2.279e+04, 1.797e+04, 1.432e+04, 1.155e+04, 9.436e+03, 7.814e+03,
              .
              .
              .
              2.253e+01, 2.233e+01, 2.213e+01, 2.194e+01, 2.175e+01, 2.156e+01,
              2.138e+01]),
 'pe': 625.6699690326266,
 'z': 29}
 ------------------
 
 Water:
 {'compton': 0.1636710077950889,
 'density': 1.0,
 'mu': array([5.33  , 4.026 , 3.126 , 2.487 , 2.021 , 1.672 , 1.408 , 1.203,
                .
                .
                .
              0.1518, 0.1515, 0.1512, 0.1508, 0.1505, 0.1502, 0.1499, 0.1496,
              0.1493, 0.149 , 0.1487, 0.1484, 0.1481, 0.1478, 0.1475]),
 'pe': 5058.233649345908,
 'z': 7.420007543374948}
> --------------------------------------------------------------------------- >  

Attenuation data can also generated for a given compound by specifying its 
molecular formula and density.

> --------------------------------------------------------------------------- >  
mu_handle.create_compound_mu(compound_formula='NaCl', compound_name='salt',
                             density=2.16)
print('Salt:', mu_handle.compound['salt'])

Output:
Attenuation Data generated for salt, NaCl.

Salt:
{'compton': 0.2831475714237009,
 'density': 2.16,
 'mu': array([40.23  , 30.52  , 23.68  , 18.74  , 15.07  , 12.3   , 10.17  ,
              .
              .
              .
              0.1348,  0.1344,  0.134 ,  0.1336,  0.1333,  0.1329,  0.1325,
              0.1321,  0.1318,  0.1314,  0.131 ]),
 'pe': 87277.26936840561,
 'z': 14.315062719492778}
> --------------------------------------------------------------------------- >  

Target materials or Materials of interests for CT segmentation such as H2O2 
(liquid threat detection) or rust, FeO2 (in metal assembly inspection) can be 
separately created and accessed in a similar manner as normal compounds, using 
the method self.create_target_mu() and attribute like self.target['H2O2']. 

Once initialized, the data for a material (element, compound or target) is 
stored as a dictionary with the following keys:

- 'density' - material density in g/cc
- 'compton' - Compton scattering coefficient in 1/cm  
- 'pe'      - Pohotelectric absorption coefficient in 1/cm
- 'z'       - Atomic Number for an element or Effective atomic number for a 
              compound/target
- 'mu'      - X-ray attenuation curve - 1D array of attenuation values (in 
              cm^2/g) for the keV range specified by self.kev_range (Default: 
              10 -161 keV)
- 'lac', 'lac_i' - LAC for the i^th spectrum 
- 'HU', 'HU_i'   - Hounsfeld Units for the i^th spectrum 
('lac' and 'HU' can be accessed only after the spectral model is specified.)

The materials and their properties can be accessed using the method 
self.material;

> --------------------------------------------------------------------------- >  
print('Acrylic:', mu_handle.material('acrylic'))
print('-'*20)
print('Acrylic Z:', mu_handle.material('acrylic', 'z'))

Output:

Acrylic:
{'compton': 0.16904512642438155,
 'density': 1.18,
 'mu': array([3.398 , 2.616 , 2.063 , 1.662 , 1.364 , 1.139 , 0.9664, 0.8314,
              .
              .
              .
              0.1352, 0.1349, 0.1346, 0.1344, 0.1341, 0.1339, 0.1336, 0.1334,
              0.1331, 0.1329, 0.1326, 0.1324, 0.1321]),
 'pe': 3804.98491468153,
 'z': 6.777477825789594}
-------------------

Acrylic Z: 6.777477825789594
> --------------------------------------------------------------------------- >  


* Methods:

__init__()                  - Constructor
create_compound_mu()        - Create attenuation data for a compound 
                              specified by its molecular formula and density 
                              in g/cc
create_targets_mu()         - Create attenuation data for a target material 
                              specified by its molecular formula and density 
                              in g/cc
material()                  - Get attenuation data for a specified material
calculate_lac_hu_values()   - Calculate the LAC / Hounsfeld for a given 
                              material and spectral model

* Attributes:

element                     - dictionary of periodic leement from Z = 1-100
compound                    - dictionary of current compounds retained by 
                              the mu_handler
target                      - dictionary of current targets retained by 
                              the mu_handler
                              
curr_compounds_list         - list of compounds currently saved in DEBISim
curr_targets_list           - list of compounds currently saved in DEBISim
elements_list               - list of the atomic symbols of all elementa
f_loc                       - dictionary of dbase file locations in DEBiSim
kev_range                   - Current Energy range for attenuation curves 
                              (default: 10 - 161 keV with 1 keV)
materials_list              - list of all saved materials including elements, 
                              compounds and targets 
--------------------------------------------------------------------------------
"""

import os
import re

import numpy as np
from numpy import dtype, loadtxt

from lib import MU_DIR, ROOT_DIR
from lib.misc.util import get_logger
from lib.misc.ctlib import calculate_pe_compton_coeffs, ZEFF_EXPONENT


def parse_formula(formula):
    """
    Parse a chemical formula without brackets, e.g. 'C2H3Cl' or
    'H2ONa0.01Cl0.01', into {element symbol: number of atoms}.
    """
    tokens = re.findall(r'([A-Z][a-z]?)(\d*\.?\d*)', formula)
    if not tokens or ''.join(s + n for s, n in tokens) != formula:
        raise ValueError(f"Cannot parse chemical formula '{formula}'")

    atoms = {}
    for symbol, count in tokens:
        atoms[symbol] = atoms.get(symbol, 0.0) + (float(count) if count else 1.0)
    return atoms


class MuDatabaseHandler(object):
    """
    ----------------------------------------------------------------------------

    This module is responsible for handling the NIST XCOM database for generating
    and managing attenuation response data for elements, compounds and target
    materials. The attenuation curve in the CT simulation for DEBISim is derived
    from the NIST XCOM Photon Cross Sections Database [1] which is based on a
    FORTRAN script that handles the attenuation data. The modules performs two
    functions: (i) it acts as a Python wrapper for creating and managing the
    attenuation data obtained from the XCOM database, and (ii) single-/dual-energy
    CT coefficients from the response curves to be put to use in the simulation.
    Any material, with the knowledge of chemical formula can be conveniently
    created and used in the dataset generation script or in the Simulator GUI.

    The Database Handler contains supports for:
    (i)   Obtaining attenuation / CT coefficient data for atomic elements
    (ii)  Creating  attenuation / CT coefficient data for compounds
    (iii) Creating  attenuation / CT coefficient data for target materials
    (iv)  Obtaining attenuation / CT coefficient data for compounds
    (v)   Obtaining attenuation / CT coefficient data for target materials

    The CT coefficients used here are Compton coefficients, PE coefficients,
    Effective Atomic Number and Density. Upon selection of the forward projection
    model, the linear attenuation coefficient (LAC) and Hounsfeld values are also
    added to the list of coefficient values.
    ----------------------------------------------------------------------------
    """

    # Attributes

    # file locations
    f_loc = {
        'mu_dir': os.path.join(ROOT_DIR, 'include/mu/'),
        'elements_dbase': os.path.join(ROOT_DIR,'include/mu/elements/'),
        'compounds_dbase': os.path.join(ROOT_DIR,'include/mu/compounds/'),
        'targets_dbase': os.path.join(ROOT_DIR, 'include/mu/targets/'),
        'elements_density': os.path.join(ROOT_DIR,'include/mu/elements_density.txt'),
        'compounds_density': os.path.join(ROOT_DIR,'include/mu/compounds_density.txt'),
        'targets_density': os.path.join(ROOT_DIR,'include/mu/targets_density.txt'),
        'compounds_zeff': os.path.join(ROOT_DIR,'include/mu/compounds_zeff.txt'),
        'targets_zeff': os.path.join(ROOT_DIR,'include/mu/targets_zeff.txt'),
    }

    # List of symbols for periodic elements
    elements_list = ['H', 'He',  'Li', 'Be', 'B',   'C',  'N',  'O',  'F',  'Ne',
                     'Na', 'Mg', 'Al', 'Si', 'P',   'S',  'Cl', 'Ar', 'K', 'Ca',
                     'Sc', 'Ti', 'V',  'Cr', 'Mn',  'Fe', 'Co', 'Ni', 'Cu', 'Zn',
                     'Ga', 'Ge', 'As', 'Se', 'Br',  'Kr', 'Rb', 'Sr', 'Y', 'Zr',
                     'Nb', 'Mo', 'Tc', 'Ru', 'Rh',  'Pd', 'Ag', 'Cd', 'In', 'Sn',
                     'Sb', 'Te', 'I',  'Xe', 'Cs',  'Ba', 'La', 'Ce', 'Pr', 'Nd',
                     'Pm', 'Sm', 'Eu', 'Gd', 'Tb',  'Dy', 'Ho', 'Er', 'Tm', 'Yb',
                     'Lu', 'Hf', 'Ta', 'W',  'Re',  'Os', 'Ir', 'Pt', 'Au', 'Hg',
                     'Tl', 'Pb', 'Bi', 'Po', 'At',  'Rn', 'Fr', 'Ra', 'Ac', 'Th',
                     'Pa', 'U',  'Np', 'Pu', 'Am',  'Cm', 'Bk', 'Cf', 'Es', 'Fm']

    curr_compounds_list = None
    curr_targets_list = None
    kev_range = range(10,161)

    element = dict()
    compound = dict()
    target = dict()

    materials_list = elements_list

    def __init__(self, debug=False, logfile=None):
        """
        -----------------------------------------------------------------------
        Constructor for MuDatabaseHandler().

        -----------------------------------------------------------------------
        """

        self.debug = debug
        
        if self.debug: 
            if logfile is None: 
                raise IOError("Must specify logger for debuging")
            else:
                self.logger = get_logger('MU_HANDLER', logfile)

                self.logger.info("Initializing MuDatabaseHandler ...")
                self.logger.info("="*80)

        # List of compounds and targets currently saved in DEBISim database
        self.curr_compounds_list = [x.replace('mass_atten_',
                                              '').replace('.txt', '')
                                    for x in os.listdir(
                                                self.f_loc['compounds_dbase'])]
        self.curr_targets_list   = [x.replace('mass_atten_',
                                               '').replace('.txt', '')
                                    for x in os.listdir(
                                                self.f_loc['targets_dbase'])]

        self.materials_list = self.materials_list + self.curr_compounds_list \
                              + self.curr_targets_list

        self.elements_density  =   loadtxt(self.f_loc['elements_density']
                                               )[:, 1]
        self.compounds_density =   loadtxt(self.f_loc['compounds_density'],
                                            dtype=dtype(str, float))[:, 1]
        self.targets_density   =   loadtxt(self.f_loc['targets_density'],
                                            dtype=dtype(str, float))[:, 1]
        self.compounds_name =   loadtxt(self.f_loc['compounds_density'],
                                            dtype=dtype(str, float))[:, 0]
        self.targets_name   =   loadtxt(self.f_loc['targets_density'],
                                            dtype=dtype(str, float))[:, 0]

        # Effective atomic numbers of compounds and targets, computed from
        # their elemental composition with effective_z() when the material
        # was created.
        self._compounds_zeff = self._read_table(self.f_loc['compounds_zeff'])
        self._targets_zeff = self._read_table(self.f_loc['targets_zeff'])

        self.metals = self.elements_list[2:4] + self.elements_list[10:13] + \
                      self.elements_list[18:31] + self.elements_list[36:50] + \
                      self.elements_list[54:83] + self.elements_list[87:]

        self.periodic_table = np.genfromtxt(
            os.path.join(MU_DIR, 'periodic_table.csv'),
            delimiter=',', dtype=None, encoding='utf-8',
            names=True)    # names=True reads header row as field names

        self.molar_masses = {row['Symbol']: row['AtomicMass']
                             for row in self.periodic_table}

        # Load Attenuation data from the database -----------------------------

        # Data for elements
        for k, elem in enumerate(self.elements_list):
            curr_elem = dict()
            curr_elem['mu'] = loadtxt(os.path.join(self.f_loc['elements_dbase'],
                                                   'mass_atten_%s.txt'%elem))

            curr_elem['density'] = float(self.elements_density[k])
            curr_elem['compton'], curr_elem['pe'] = \
                calculate_pe_compton_coeffs(self.kev_range,
                                            curr_elem['mu'],
                                            density=curr_elem['density'])
            curr_elem['z'] = k+1
            self.element[elem] = curr_elem

        # Data for compounds
        for k, mat in enumerate(self.curr_compounds_list):
            curr_mat = dict()
            curr_mat['mu'] = loadtxt(os.path.join(self.f_loc['compounds_dbase'],
                                                  'mass_atten_%s.txt'%mat))

            ind = list(self.compounds_name).index(mat)
            curr_mat['density'] = float(self.compounds_density[ind])
            curr_mat['compton'], curr_mat['pe'] = \
                calculate_pe_compton_coeffs(range(10, 10+len(curr_mat['mu'])),
                                            curr_mat['mu'],
                                            density=curr_mat['density'])
            curr_mat['z'] = float(self._compounds_zeff[mat])
            self.compound[mat] = curr_mat

        # Data for target materials
        for k, mat in enumerate(self.curr_targets_list):
            curr_mat = dict()
            curr_mat['mu'] = loadtxt(os.path.join(self.f_loc['targets_dbase'],
                                                  'mass_atten_%s.txt'%mat))
            ind = list(self.targets_name).index(mat)
            curr_mat['density'] = float(self.targets_density[ind])
            curr_mat['compton'], curr_mat['pe'] = \
                calculate_pe_compton_coeffs(range(10, 10+len(curr_mat['mu'])),
                                            curr_mat['mu'],
                                            density=curr_mat['density'])
            curr_mat['z'] = float(self._targets_zeff[mat])
            self.target[mat] = curr_mat

        if self.debug: self.logger.info("Database Contents:")
        if self.debug: self.logger.info('-'*40)
        if self.debug: self.logger.info(f"Number of Elements: {len(self.element)}")
        if self.debug: self.logger.info(f"Number of Compounds: {len(self.compound)}")
        if self.debug: self.logger.info(f"Number of Targets: {len(self.target)}")
        if self.debug: self.logger.info("="*80)
        # ---------------------------------------------------------------------

    @staticmethod
    def _read_table(path):
        """Read a 'name<whitespace>value' text table into an ordered dict."""
        rows = {}
        with open(path) as f:
            for line in f:
                if line.strip():
                    name, value = line.split()
                    rows[name] = value
        return rows
    # -------------------------------------------------------------------------

    def weight_fractions(self, formula):
        """
        -----------------------------------------------------------------------
        Elemental weight fractions of a chemical formula.

        :param formula:     chemical formula without brackets, e.g. 'C2H3Cl'
        :return:            {element symbol: fraction by weight}
        -----------------------------------------------------------------------
        """
        masses = {symbol: count * float(self.molar_masses[symbol])
                  for symbol, count in parse_formula(formula).items()}
        total = sum(masses.values())
        return {symbol: mass / total for symbol, mass in masses.items()}
    # -------------------------------------------------------------------------

    def effective_z(self, weights):
        """
        -----------------------------------------------------------------------
        Effective atomic number of a material from its elemental composition:
        the electron-fraction power law

            Z_eff = (sum_i f_i Z_i^n)^(1/n),    n = ctlib.ZEFF_EXPONENT

        where f_i is the fraction of electrons belonging to element i. This
        is the quantity ctlib.effective_atomic_number() recovers from a
        Compton/PE decomposition.

        :param weights:     {element symbol: fraction by weight}
        -----------------------------------------------------------------------
        """
        electrons = {s: w * self.element[s]['z'] / float(self.molar_masses[s])
                     for s, w in weights.items()}
        total = sum(electrons.values())
        return sum(e / total * self.element[s]['z'] ** ZEFF_EXPONENT
                   for s, e in electrons.items()) ** (1.0 / ZEFF_EXPONENT)
    # -------------------------------------------------------------------------

    def _create_material(self, kind, name, weights, density):
        """
        -----------------------------------------------------------------------
        Add or replace a material in the database. Its mass attenuation
        curve is the sum of the elemental curves weighted by weight fraction
        (the mixture rule, as used by XCOM for compounds and mixtures).

        :param kind:        'compounds' or 'targets'
        :param name:        material name
        :param weights:     {element symbol: fraction by weight}
        :param density:     density in g/cm^3
        -----------------------------------------------------------------------
        """
        total = sum(weights.values())
        weights = {s: w / total for s, w in weights.items()}

        mu = sum(w * self.element[s]['mu'] for s, w in weights.items())
        z = self.effective_z(weights)

        # newline='\n': identical files whatever platform builds them
        with open(os.path.join(self.f_loc[kind + '_dbase'],
                               'mass_atten_%s.txt' % name),
                  'w', newline='\n') as f:
            np.savetxt(f, mu[np.newaxis, :], fmt='%.6g', delimiter='\t')

        for table, value in ((kind + '_density', '%.6g' % density),
                             (kind + '_zeff', '%.4f' % z)):
            rows = self._read_table(self.f_loc[table])
            rows[name] = value
            with open(self.f_loc[table], 'w', newline='\n') as f:
                f.writelines('%s\t%s\n' % row for row in rows.items())

        curr_mat = dict(mu=mu, density=density, z=z)
        curr_mat['compton'], curr_mat['pe'] = \
            calculate_pe_compton_coeffs(self.kev_range, mu, density=density)

        if kind == 'compounds':
            if name not in self.compound:
                self.curr_compounds_list = self.curr_compounds_list + [name]
                self.materials_list = self.materials_list + [name]
            self.compound[name] = curr_mat
        else:
            if name not in self.target:
                self.curr_targets_list = self.curr_targets_list + [name]
                self.materials_list = self.materials_list + [name]
            self.target[name] = curr_mat

        if self.debug: self.logger.info(f"Attenuation Data generated for "
                                        f"{name}")
    # -------------------------------------------------------------------------

    def create_compound_mu(self, compound_formula, compound_name, density):
        """
        -----------------------------------------------------------------------
        Generate Attenuation data for a given compound specified by its chemical
        formula and density

        :param compound_formula:       Molecular formula for a compound
        :param compound_name:          Name to be assigned to the material
        :param density:                Density of the compound in g/cm^3

        :return: -
        -----------------------------------------------------------------------
        """
        self._create_material('compounds', compound_name,
                              self.weight_fractions(compound_formula), density)
    # -------------------------------------------------------------------------

    def create_mixture_mu(self, mixture_name, component_list, is_target=True,
                          density=None):
        """
        -----------------------------------------------------------------------
        Generate Attenuation data for a mixture of compounds and/or elements.

        :param mixture_name:       Name of the mixture
        :param component_list:     List of tuples of the components of the
                                   mixture in the form:
                                   (formula, fraction by weight, density in
                                   g/cc). The fractions are normalised.
        :param is_target:          Set to True if the material is a target
        :param density:            Density of the mixture in g/cm^3. When
                                   None, ideal mixing is assumed (component
                                   volumes add), which needs every component
                                   density.

        :return: -
        -----------------------------------------------------------------------
        """
        total = sum(fraction for _, fraction, _ in component_list)

        weights = {}
        for formula, fraction, _ in component_list:
            for symbol, w in self.weight_fractions(formula).items():
                weights[symbol] = weights.get(symbol, 0.0) + fraction / total * w

        if density is None:
            density = 1.0 / sum(fraction / total / rho
                                for _, fraction, rho in component_list)

        self._create_material('targets' if is_target else 'compounds',
                              mixture_name, weights, density)
    # -------------------------------------------------------------------------

    def create_targets_mu(self, target_formula, target_name, density):
        """
        -----------------------------------------------------------------------
        Generate Attenuation data for a given target specified by its chemical
        formula and density

        :param target_formula:       Molecular formula for a compound
        :param target_name:          Name to be assigned to the material
        :param density:              Density of the compound in g/cm^3

        :return: -
        -----------------------------------------------------------------------
        """
        self._create_material('targets', target_name,
                              self.weight_fractions(target_formula), density)
    # -------------------------------------------------------------------------


    def material(self, mat, prop=None):
        """
        -----------------------------------------------------------------------
        Function to read material / material properties.

        :param mat:     material name
        :param prop:    material property: {'compton', 'pe', 'z', 'mu', 'density'}
        :return:   material dictionary or property value
        -----------------------------------------------------------------------
        """

        if mat in list(self.element.keys()):
            if prop is None: return self.element[mat]
            else:            return self.element[mat][prop]

        elif mat in list(self.compound.keys()):
            if prop is None: return self.compound[mat]
            else:            return self.compound[mat][prop]

        elif mat in list(self.target.keys()):
            if prop is None: return self.target[mat]
            else:            return self.target[mat][prop]
        else:
            print("Unknown Material!")
            print("Select from the current material list or add the new "
                  "material to the list!")

            raise IOError

    # -------------------------------------------------------------------------

    def calculate_lac_hu_values(self, mat, spectrum_list):
        """
        -----------------------------------------------------------------------
        Calculate the LAC and HU values for the given material and spectrum.

        Uses energy-weighted LAC to match the forward model energy loop
        which weights each keV bin by ``spectrum[i] * e`` (detector energy
        response).  The thin-sample LAC is:

            LAC = sum(w_e * mu_e * rho) / sum(w_e)

        where w_e = spectrum[e] * e.  This produces HU values consistent
        with the reconstructed image.

        :param mat:             material name
        :param spectrum_list:   spectrum array or list of 1D spectra
        :return:
        -----------------------------------------------------------------------
        """

        def set_atten_coeffs(cmat, spec, k=None):
            """
            -----------------------------------------------------
            Sets LAC / HU for given material and spectrum.
            Uses energy-weighted formula matching the forward
            model accumulation loop.

            :param cmat:    material
            :param spec:    1D spectrum
            :param k:       coefficient suffix
            :return:
            -----------------------------------------------------
            """

            def _energy_weighted_lac(mu_arr, density, spec_arr):
                """Compute LAC using energy-weighted spectrum.

                The forward model (debisim_pipeline.py line 903) weights
                each keV bin by spectrum[i] * e, where e is the energy in
                keV (starting from 10 keV at index 0).  The HU reference
                LAC must use the same weighting for consistency.
                """
                s_len = min(spec_arr.size, mu_arr.size)
                energies = np.arange(10, 10 + s_len, dtype=np.float64)
                weights = spec_arr[:s_len].astype(np.float64) * energies
                w_sum = weights.sum()
                if w_sum == 0:
                    return 0.0
                return float(np.sum(
                    weights * mu_arr[:s_len].astype(np.float64) * density
                ) / w_sum)

            if cmat in self.element.keys():
                self.element[cmat]['lac%s'%k] = _energy_weighted_lac(
                    self.element[cmat]['mu'],
                    self.element[cmat]['density'], spec)

                self.element[cmat]['HU%s'%k] = (self.element[cmat]['lac%s'%k]
                - self.compound['water']['lac%s'%k])/self.compound['water']['lac%s'%k]*1000

            elif cmat in self.compound.keys():
                self.compound[cmat]['lac%s'%k] = _energy_weighted_lac(
                    self.compound[cmat]['mu'],
                    self.compound[cmat]['density'], spec)

                self.compound[cmat]['HU%s'%k] = (self.compound[cmat]['lac%s'%k]
                - self.compound['water']['lac%s'%k])/self.compound['water']['lac%s'%k]*1000

            elif cmat in self.target.keys():
                self.target[cmat]['lac%s'%k] = _energy_weighted_lac(
                    self.target[cmat]['mu'],
                    self.target[cmat]['density'], spec)

                self.target[cmat]['HU%s'%k] = (self.target[cmat]['lac%s'%k]
                - self.compound['water']['lac%s'%k])/self.compound['water']['lac%s'%k]*1000

            else:
                self.logger.info("Unknown Material!")
                self.logger.info("Select from the current material list or add the new "
                      "material to the list!")

                raise IOError
            # -----------------------------------------------

        if isinstance(spectrum_list, list):
            for ind, curr_spec in enumerate(spectrum_list):
                set_atten_coeffs(mat, curr_spec, k='_%i'%(ind+1))
        else:
            set_atten_coeffs(mat, spectrum_list, k='')
    # -------------------------------------------------------------------------

# =============================================================================
# Class Ends
# =============================================================================


if __name__=="__main__":
    mu_handler = MuDatabaseHandler()
