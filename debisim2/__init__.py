"""DEBISim2: a simulation pipeline for single and dual energy CT baggage
scans."""

import os

PACKAGE_DIR                 = os.path.dirname(os.path.abspath(__file__))

# data shipped with the package
DATA_DIR                    = os.path.join(PACKAGE_DIR, 'data')
MU_DIR                      = os.path.join(DATA_DIR, 'mu')
SPECTRA_DIR                 = os.path.join(DATA_DIR, 'spectra')

# Configs, user-supplied shapes / STL pools and results are not part of the
# package.  In a source checkout they sit next to it; an installed copy uses
# the directory it is run from.
_CHECKOUT_DIR               = os.path.dirname(PACKAGE_DIR)
WORK_DIR                    = _CHECKOUT_DIR \
    if os.path.isdir(os.path.join(_CHECKOUT_DIR, 'configs')) else os.getcwd()

CONFIG_DIR                  = os.path.join(WORK_DIR, 'configs')
EXAMPLE_DIR                 = os.path.join(WORK_DIR, 'examples')
RESULTS_DIR                 = os.path.join(WORK_DIR, 'results')
DEFAULT_SIM_DIR             = os.path.join(RESULTS_DIR, 'default_sim_dir')

# voxelized custom shapes (.fits.gz / mesh files)
CUSTOM_SHAPES_DIR           = os.path.join(EXAMPLE_DIR, 'custom_shapes')

# STL object pool directories
STL_POOLS_DIR               = os.path.join(EXAMPLE_DIR, 'stl_pools')
STL_BAGS_DIR                = os.path.join(STL_POOLS_DIR, 'bags')
STL_THREATS_DIR             = os.path.join(STL_POOLS_DIR, 'threats')
STL_FIREARMS_DIR            = os.path.join(STL_THREATS_DIR, 'firearms')
STL_SHARP_DIR               = os.path.join(STL_THREATS_DIR, 'sharp_objects')
STL_EXPLOSIVES_DIR          = os.path.join(STL_THREATS_DIR, 'explosives')
STL_OTHER_THREATS_DIR       = os.path.join(STL_THREATS_DIR, 'other')
STL_FILLERS_DIR             = os.path.join(STL_POOLS_DIR, 'fillers')
STL_LIQUID_CONTAINERS_DIR   = os.path.join(STL_POOLS_DIR, 'liquid_containers')
