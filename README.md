> ## ⚠️ AI Slop Disclaimer
>
> **This fork and most of its documentation were written with the help of
> Claude (Anthropic's LLM).** While I've stress-tested it on real hardware and
> every bug we hit during that test is now fixed in the code base, please
> understand the implications:
> * 90% of code is vibe coded.
> * I have been doing some manual reviews.
> * Seems to be more functional then forked DEBSim2.0, but would not trust it for real world work.

### DEBISim2.0 - A Simulation Pipeline for Dual Energy CT-based Baggage Inspection Systems

DEBISim (Dual Energy Baggage Image Simulator) is a Python-based 3D CT Simulation library for Single and Dual energy X-ray image data generation. This library is designed to aid in the development, testing and evaluation of Single and Dual Energy CT based target detection systems for airport baggage screening and other CT imaging applications requiring anomaly detection. 

The software package presents a simulation pipeline for developing algorithms for baggage inspection scanners and in other similar security screening applications. CT-based target detection systems in general require generating testing and training data by packing and scanning a large number of real bags with real threat materials. Since DEBISim incorporates a complete simulation of physical phenomena involving X-ray transmission, attenuation and detection and also provides a user-configurable scanner geometry, it is an alternative to physically scanning CT baggages for data generation. DEBISim also knows about the wide range of materials (and threat materials) that are encountered in a scanned bag and includes support for simulating them while packing virtual bags.

The DEBISim package includes the following features:

 - Fast and automated generation of randomized baggage CT datasets for target material detection.
 - User-specified baggage data generation using baggage/phantom templates.
 - Generation of single and dual-energy CT X-ray projection data and output images.
 - Support for parallel-beam CT scanner models with user-specified geometry.
 - GUI support for both randomized and user-interactive data generation for baggage inspection (lim. access).
 - User-interactive graphical support for generating simulated test cases of 3D baggage CT volumes  (lim. access).

This repository consists of the latest version of our software (DEBISim2.0). The original DEBISim simulator is a Python2-based package which can be downloaded from this [link](https://engineering.purdue.edu/RVL/debisim/html/attachments/DebiSim-1.2.0.tar.gz). The complete description of DEBISim, its modules and its usage can be obtained from its official [webpage](https://engineering.purdue.edu/RVL/debisim/html/mainpage.html#setup-and-installation).

![](figures/debisim_pipeline_3.png)

DEBISim2.0 is a limited access, open-source version of our simulator which is Python3-based and has the following additional features:

- controlled generation of metal objects / clutter in baggage scans for studying metal artifact reduction.
- controlled generation of target materials within simulated bags for X-ray based material detection.
- plotting and analysis of the material-based statistics of the scanned bag during simulation.

To know more about the mechanism behind the simulator, read our supporting research article: '[DEBISim: A simulation pipeline for dual energy CT-based baggage inspection systems](https://content.iospress.com/articles/journal-of-x-ray-science-and-technology/xst200808)'.

#### Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- An NVIDIA GPU with a current driver, on Windows or Linux. PyTorch and the ASTRA toolbox are installed as wheels that bring their own CUDA runtime.
- For dual energy decomposition only: the CUDA Toolkit (12 or newer), CMake and a C++ compiler (Visual Studio 2022 on Windows) to build the Gpufit library.

#### Setup and Installation

This repository is a fork of [avm-debatr/debisim2](https://github.com/avm-debatr/debisim2).

```bash
git clone https://github.com/MBasala/debisimpp.git debisim2
cd debisim2
uv sync
```

`uv sync` creates `.venv/` with the `debisim2` package (the code in `debisim2/`, installed in editable mode) and every dependency pinned in `uv.lock`. Single energy simulations work at this point.

##### Gpufit

The dual energy decomposition block fits the Compton / photoelectric line integrals on the GPU with a [fork of Gpufit](https://github.com/MBasala/Gpufit) that adds the DEBISim models. `uv sync` installs its Python wrapper, pinned to one commit in `pyproject.toml`; the CUDA library has to be compiled for the GPU of the machine:

```bash
# Windows (PowerShell)
deps\gpufit\build_gpufit.ps1

# Linux
bash deps/gpufit/build_gpufit.sh
```

The script fetches the Gpufit sources at the pinned commit into `deps/Gpufit_build/`, builds them for the compute capability reported by `nvidia-smi` and copies the library into the `pygpufit` package of `.venv/`. Run it again when `uv sync` reinstalls `pygpufit`. Without the library, configs with `decomposer='cdm'` stop with an error that names this script.

##### Tests

```bash
uv run pytest
```

Tests that need a CUDA GPU are skipped on machines without one.

##### Docker

`docker/README.md` describes the image, which builds the Gpufit library itself.

##### Pre-saved models

Custom shapes and STL object pools are optional and not part of the repository. They are read from `examples/custom_shapes/` and `examples/stl_pools/` when present. The pre-saved custom shapes and phantom shape lists of the original DEBISim can be downloaded from this [link](https://engineering.purdue.edu/RVL/debisim/html/attachments/github/examples.tar.gz) into the `examples/` directory.

#### Usage

##### Baggage Simulation 
Baggage datasets can be simulated using DEBISim by running the following command from the repository root:

```bash
uv run debisim2 --config=configs/config_default_parallelbeam_3d.py --sim_dir=results/example_default_parallelbeam_3d/ --num_bags=10
```

`python -m debisim2` is equivalent, and `--seed` makes a dataset reproducible. The parameters for running the simulation are specifed in a configuration file `config.py` which provides the details for the scanner setup, the scanner geometry. the X-ray source and the baggage configuration. Examples of config files are provided in the `configs/` directory and can be refered to by the user to create their own configurations for baggage simulation.

Each bag is written to `<sim_dir>/simulation_NNN/` with the ground truth volumes in `ground_truth/`, the reconstructed images in `images/` (and a DICOM series with an RT-Struct in `images/dicom/` when the config sets `dicom_output=True`) and, when requested, the sinograms in `projections/`.

The current version of DEBISim 2.0 does not contain the GUI support as in the original DEBISim - to access these, please contact the authors.

#### Simulation Examples

##### 3D Baggage Image Examples from a Simulated Dataset 
![](figures/custom_shapes_ds_3.png)

##### A closer Look at the objects spawned within a simulated bag 
![](figures/sim_example_3.png)

#### License
DEBISim2 is distributed under the GNU General Public License, version 3 (see `LICENSE`). Copyright © 2023, Robot Vision Lab, Purdue University. The licences of the third-party components are listed in `LICENSES.md`.

#### Citation

All publications using DEBISim or its datasets must cite the following paper:

```bibtex
@article{manerikar2021debisim,
  title={DEBISim: A simulation pipeline for dual energy CT-based baggage inspection systems}, 
  author={Manerikar, Ankit and Li, Fangda and Kak, Avinash C}, 
  journal={Journal of X-Ray Science and Technology}, 
  volume={29},
  pages={259--285},
  year={2021}
}
```


#### Contact

The authors can be contacted at [amanerik@purdue.edu](amanerik@purdue.edu) (Ankit Manerikar) and [li1208@purdue.edu](li1208@purdue.edu) (Fangda Li). 
