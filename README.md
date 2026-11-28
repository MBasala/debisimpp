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

- Python3  (>=3.12, <3.13)
- CUDA Toolkit (>=v12.0)
- For GPU Support: PyTorch , pyGpufit 
- The ASTRA toolbox

#### Setup and Installation

##### Download
The code package can be cloned from the git repository using:

```bash
git clone https://github.com/avm-debatr/debisim2.git
```

Before running the simulation scripts, the following steps must be taken for installation:

##### Anaconda Environment Setup

The conda environment for the code can be created using the `environment.yaml` file provided with the scripts.

```bash
cd debisim2
conda env create --name debienv --file=environment.yaml
conda activate debienv
```
The following packages need to be downloaded additionally as per the simulation requirements:

##### ASTRA Toolbox

- This toolbox is essential for the Forward Model block to work. For use with DEBISim, ASTRA (mostly written in C) needs to be installed from source with Python bindings. Check the ASTRA homepage for [Linux installation](https://www.astra-toolbox.com/docs/install.html#linux-from-source) for instructions on how to install the package in your own machine.
- Make sure that the machine has CUDA (5.5 or higher) installed on it before installing ASTRA.

##### Gpufit
PyGpufit is required to speed up the operation of the dual energy decomposition block in the simulation pipeline. This package must be installed and set up as follows:

- Download the Gpufit package from GitHub:
```bash
git clone https://github.com/gpufit/Gpufit.git Gpufit
```
- Add the files `compton_pe.cuh`, `kn_pe.cuh`, `models.cuh` from `deps/gpufit/` directory in our repo to `<path to gpufit>/Gpufit/models/`  
- Replace the file `<path to gpufit>/Gpufit/constants.cuh` with the one in `deps/gpufit/`.
- Replace the file `<path to gpufit>/Gpufit/python/pygpufit/gpufit.py` with the one in `deps/gpufit/`.
- Complete the Gpufit installation:

```bash
cd Gpufit
mkdir build
cd build
cmake -DCMAKE_BUILD_TYPE=RELEASE ../
make
```

- Finish by installing the Python bindings for Gpufit:

```bash
cd pyGpufit/dist
pip install pyGpufit-1.2.0-py2.py3-none-any.whl
```

##### Pre-saved models

The pre-saved custom shapes and phantom shape lists can be downloaded from this [link](https://engineering.purdue.edu/RVL/debisim/html/attachments/github/examples.tar.gz) into the `examples/` directory.

Simulation examples for different scanner configurations described in `configs/` directory can be downloaded from this [link](https://engineering.purdue.edu/RVL/debisim/html/attachments/github/results.tar.gz) into the `results/` directory.

#### Usage

##### Baggage Simulation 
Baggage datasets can be simulated using DEBISim by running the following command:

```bash
python run_dataset_generator.py --config=configs/config_default_parallelbeam_3d.py --sim_dir=results/example_default_parallelbeam_3d/ --num_bags=10
```

The parameters for running the simulation are specifed in a configuration file `config.py` which provides the details for the scanner setup, the scanner geometry. the X-ray source and the baggage configuration. Examples of config files are provided in the `configs/` directory and can be refered to by the user to create their own configurations for baggage simulation.

The current version of DEBISim 2.0 does not contain the GUI support as in the original DEBISim - to access these, please contact the authors.

#### Simulation Examples

##### 3D Baggage Image Examples from a Simulated Dataset 
![](figures/custom_shapes_ds_3.png)

##### A closer Look at the objects spawned within a simulated bag 
![](figures/sim_example_3.png)

#### License
Public Domain, Copyright © 2023, Robot Vision Lab, Purdue University.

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
