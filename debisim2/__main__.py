# -----------------------------------------------------------------------------
"""debisim2: Run the generator for creating randomized CT datasets using the
             DEBISim pipeline.

Usage:

    debisim2 --config=configs/config_default_parallelbeam_3d.py \\
             --sim_dir=results/example/ --num_bags=10

(or ``python -m debisim2 ...``)
"""

__author__    = "Ankit Manerikar"
__copyright__ = "Copyright (C) 2021, Robot Vision Lab"
__date__      = "3rd February, 2021"
__credits__   = ["Ankit Manerikar", "Fangda Li"]
__license__   = "GPL-3.0-only"
__version__   = "2.0.0"
__maintainer__= ["Ankit Manerikar", "Fangda Li"]
__email__     = ["amanerik@purdue.edu", "li1208@purdue.edu"]
__status__    = "Prototype"
# -----------------------------------------------------------------------------

import os
import argparse
import importlib.util as config_loader

from debisim2.dataset_generator import run_xray_dataset_generator
from debisim2 import CONFIG_DIR, RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(
                    prog='debisim2',
                    description='Dataset Generator for DEBISim: \n'
                                '-----------\n'
                                'The script generates a simulated CT dataset'
                                ' of randomized baggage configurations. '
                                'The simulation parameters are specified using '
                                'a config.py file - these include setting up '
                                'the scanner + X-ray source/detector, '
                                'the types of objects of objects to be spawned '
                                'in the bag as well as the DE decomposition '
                                '+ reconstruction parameters.'
                                'Examples of config.py files are provided in '
                                'configs/ directory for different scanners '
                                'and scanner geometries')

    parser.add_argument('--config',
                        default=os.path.join(CONFIG_DIR,
                                             'config_default_parallelbeam_3d.py'),
                        help='config file location',
                        dest='config'
                        )

    parser.add_argument('--sim_dir',
                        default=os.path.join(RESULTS_DIR,
                                             'example_default_parallelbeam_3d/'),
                        help='simulation directory for saving output'
                        )

    parser.add_argument('--num_bags',
                        default=1,
                        help='number of bags to simulate',
                        type=int
                        )

    parser.add_argument('--num_workers',
                        default=1,
                        help='number of parallel worker processes (default: 1 = sequential)',
                        type=int
                        )

    parser.add_argument('--compress_dicom',
                        action='store_true',
                        default=False,
                        help='compress DICOM output folder into a .zip archive '
                             'and remove the uncompressed directory to save disk space'
                        )

    parser.add_argument('--monolithic_output',
                        action='store_true',
                        default=False,
                        help='write all output into a single .tar.gz archive '
                             'using a dedicated writer subprocess (faster I/O)')

    parser.add_argument('--compression_threads',
                        type=int,
                        default=0,
                        help='CPU threads for archive compression '
                             '(0=auto, requires pigz for parallel gzip)')

    parser.add_argument('--seed',
                        type=int,
                        default=None,
                        help='dataset seed; bag i is reproducible from '
                             '(seed, i). Random when omitted.')

    args = parser.parse_args()

    spec = config_loader.spec_from_file_location("config.params",
                                                 args.config)
    config = config_loader.module_from_spec(spec)
    spec.loader.exec_module(config)

    config.params['sim_dir'] = args.sim_dir

    config.params['num_bags'] = range(1, args.num_bags+1)
    config.params['num_workers'] = args.num_workers
    # CLI flags override config only when explicitly passed
    if args.compress_dicom:
        config.params['compress_dicom'] = True
    if args.monolithic_output:
        config.params['monolithic_output'] = True
    if args.compression_threads > 0:
        config.params['compression_threads'] = args.compression_threads
    if args.seed is not None:
        config.params['seed'] = args.seed
    run_xray_dataset_generator(**config.params)


if __name__ == '__main__':
    main()
# ----------------------------------------------------------------------------
