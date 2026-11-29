# Docker

All commands run from the repository root, which is the build context.

## Files

| File | Purpose |
|------|---------|
| `Dockerfile` | Main image: builds `libGpufit.so`, installs the project from `pyproject.toml` + `uv.lock`, runs the `debisim2` command |
| `docker-compose.yml` | Single service `debisim2p5` that builds and runs the main image with GPU access |
| `extra/Dockerfile` | Main image plus the local `examples/` directory (custom shapes, STL pools) |
| `extra/Dockerfile.dockerignore` | Build-context filter for `extra/Dockerfile` |
| `../.dockerignore` | Build-context filter for `Dockerfile` (allowlist) |

## Build

Requires Docker with BuildKit. Network access is needed for the base images,
the Gpufit sources and the Python packages.

```bash
docker compose -f docker/docker-compose.yml build
```

The image is tagged `fly0ut/debisim2p5:cuda<CUDA_VERSION>`. `CUDA_VERSION`
(default `12.8.1`) sets both the build argument and the tag:

```bash
CUDA_VERSION=12.8.1 docker compose -f docker/docker-compose.yml build
```

`CUDA_VERSION` selects the `nvidia/cuda` base images and the toolkit Gpufit is
compiled with. Gpufit is compiled for `sm_75` through `sm_120`, which needs
CUDA 12.8 or newer. torch and its CUDA runtime come from `uv.lock` and do not
change with this argument.

The extra image is built on top of the main one and needs a populated
`examples/` directory in the working tree:

```bash
docker build -f docker/extra/Dockerfile -t debisim2p5-extra .
```

## Run

Running needs the NVIDIA Container Toolkit. The entry point is the `debisim2`
command; arguments after the service or image name are passed to it.

```bash
# Default command: calibration phantom, output in ./results
docker compose -f docker/docker-compose.yml run --rm debisim2p5

# Another config
docker compose -f docker/docker-compose.yml run --rm debisim2p5 \
    --config configs/config_2_firearm_only_parallelbeam_3d_dect.py \
    --sim_dir results/firearms/ --num_bags 1

# Test suite
docker compose -f docker/docker-compose.yml run --rm --entrypoint pytest debisim2p5
```

The compose service mounts `results/` read-write and `examples/stl_pools/`
read-only. `configs/`, `tests/` and `benchmarks/` are copied into `/app`, the
working directory.

## How the Gpufit library gets in

`pyproject.toml` pins `pygpufit` to one commit of
`https://github.com/MBasala/Gpufit.git`. That dependency installs only the
Python wrapper. Stage 1 of `Dockerfile` reads the same commit hash from
`pyproject.toml`, fetches the sources at that commit, compiles `libGpufit.so`
with the CUDA toolkit of the devel image, and stage 2 copies it into the
installed package at `/app/.venv/lib/python3.12/site-packages/pygpufit/`.
Changing the pin in `pyproject.toml` (and re-locking) is the only step needed
to move both to another commit.

## Licence

The image contains DEBISim2 and ASTRA, both GPL-3.0, and is distributed under
GPL-3.0 with this repository as the corresponding source.
