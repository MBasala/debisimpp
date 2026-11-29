# Licences

## DEBISim2

DEBISim2 is distributed under the GNU General Public License, version 3
(`LICENSE`). Copyright (C) Robot Vision Lab, Purdue University, and the
DEBATR Project.

The original sources carried "Public Domain" in their headers and README next
to the GPL-3.0 `LICENSE` file of the same repository. This fork states GPL-3.0
throughout: it is the licence of the `LICENSE` file, and the one required to
distribute the software together with ASTRA.

## Dependencies

Installed by `uv sync`; versions are pinned in `uv.lock`.

| Package | Licence |
|---------|---------|
| [ASTRA Toolbox](https://github.com/astra-toolbox/astra-toolbox) | GPL-3.0 |
| [Gpufit](https://github.com/MBasala/Gpufit) (fork with the DEBISim models) | MIT |
| PyTorch | BSD-3-Clause |
| NumPy | BSD-3-Clause |
| SciPy | BSD-3-Clause |
| scikit-image | BSD-3-Clause |
| astropy | BSD-3-Clause |
| psutil | BSD-3-Clause |
| python-zstandard | BSD-3-Clause |
| Pillow | MIT-CMU |
| pydicom | MIT |
| trimesh | MIT |
| tabulate | MIT |
| tqdm | MIT / MPL-2.0 |
| torchvision (optional, `two-view` extra) | BSD-3-Clause |

ASTRA is GPL-3.0 and DEBISim2 imports it, so binaries and Docker images that
contain both are distributed under GPL-3.0 with this repository as the
corresponding source. The CUDA runtime libraries that the PyTorch and ASTRA
wheels install are covered by the
[NVIDIA CUDA EULA](https://docs.nvidia.com/cuda/eula/).

## Bundled data

| Data | Origin |
|------|--------|
| `debisim2/data/mu/elements/` | Elemental mass attenuation curves computed with NIST XCOM (public domain, U.S. Government work) |
| `debisim2/data/mu/compounds/`, `targets/` | Built from the elemental curves by `scripts/build_material_database.py`; compositions and densities from NIST, ICRU Report 44, NIST ESTAR and the CRC Handbook, as cited in that script |
| `deps/xcom/` | NIST XCOM program and database (public domain); not used at run time |

## Docker images

| Component | Licence |
|-----------|---------|
| NVIDIA CUDA base image | [NVIDIA Deep Learning Container License](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license) |
| Ubuntu | Various free software licences |
| Python | PSF License |
