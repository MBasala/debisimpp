# syntax=docker/dockerfile:1
# ===========================================================================
# DEBISim2 Docker image (build context: repository root)
#
#   Stage 1 (gpufit-builder): build libGpufit.so from the Gpufit commit
#                             pinned in pyproject.toml
#   Stage 2 (deps-builder):   uv sync --frozen from pyproject.toml + uv.lock
#                             into /app/.venv, then add libGpufit.so
#   Stage 3 (runtime):        CUDA base image + venv + configs/tests/benchmarks
#
# Build arg:
#   CUDA_VERSION  - nvidia/cuda image version (default: 12.8.1). It selects
#                   the base images and the toolkit Gpufit is compiled with.
#                   torch and its CUDA runtime come from uv.lock regardless.
#
# Usage:
#   docker compose -f docker/docker-compose.yml build
#   CUDA_VERSION=<x.y.z> docker compose -f docker/docker-compose.yml build
#
# Requires: BuildKit, NVIDIA Container Toolkit at run time
# ===========================================================================

ARG CUDA_VERSION=12.8.1

# ---- Stage 1: Build the native Gpufit library ----------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS gpufit-builder
ARG CUDA_VERSION

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
        ca-certificates cmake git \
    && rm -rf /var/lib/apt/lists/*

# pyproject.toml is the single source of the pinned Gpufit commit
# (the 40 hex characters after "Gpufit.git@" in the pygpufit dependency).
COPY pyproject.toml /tmp/pyproject.toml

RUN set -eu; \
    commit="$(sed -n 's/.*Gpufit\.git@\([0-9a-f]\{40\}\).*/\1/p' /tmp/pyproject.toml)"; \
    if [ "${#commit}" -ne 40 ]; then \
        echo "expected exactly one 'Gpufit.git@<40 hex>' pin in pyproject.toml, got: '${commit}'" >&2; \
        exit 1; \
    fi; \
    git init -q /build/src; \
    git -C /build/src fetch -q --depth 1 https://github.com/MBasala/Gpufit.git "${commit}"; \
    git -C /build/src checkout -q FETCH_HEAD; \
    test "$(git -C /build/src rev-parse HEAD)" = "${commit}"

WORKDIR /tmp/gpufit_build

# Gpufit uses legacy FindCUDA/CUDA_SELECT_NVCC_ARCH_FLAGS which doesn't
# know sm_100+ (Blackwell).  Replace the call with a direct set and pass the
# -gencode flags explicitly.
# sm_120 = RTX 5090/5080 (Blackwell consumer), sm_100 = Blackwell data center
RUN sed -i \
        's/CUDA_SELECT_NVCC_ARCH_FLAGS( code_generation_flags "${CUDA_ARCHITECTURES}" )/set( code_generation_flags "" )/' \
        /build/src/Gpufit/CMakeLists.txt && \
    grep -q 'set( code_generation_flags "" )' /build/src/Gpufit/CMakeLists.txt && \
    cmake /build/src \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_TESTING=OFF \
        -DCUDA_NVCC_FLAGS="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 -gencode arch=compute_120,code=sm_120"

RUN cmake --build . --target Gpufit --parallel $(nproc) && \
    install -D -m 0644 Gpufit/libGpufit.so /out/libGpufit.so

# ---- Stage 2: Install the project and its locked deps into a venv --------
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04 AS deps-builder
ARG CUDA_VERSION

ENV DEBIAN_FRONTEND=noninteractive

# git: the pygpufit dependency is a git source in uv.lock
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git python3.12 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /usr/local/bin/uv

# Use the distro interpreter (same path in the runtime stage) and build the
# environment at the path it will have at run time.
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_PYTHON=/usr/bin/python3.12 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /src

# Dependencies first so source edits do not invalidate this layer
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY README.md LICENSE ./
COPY debisim2/ ./debisim2/
RUN uv sync --frozen --no-editable

# The pygpufit install is pure Python; add the native library next to
# gpufit.py, where it is loaded from.
RUN --mount=type=bind,from=gpufit-builder,source=/out,target=/gpufit \
    test -f /app/.venv/lib/python3.12/site-packages/pygpufit/gpufit.py && \
    install -m 0644 /gpufit/libGpufit.so \
        /app/.venv/lib/python3.12/site-packages/pygpufit/libGpufit.so

# ---- Stage 3: Runtime image -----------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04
ARG CUDA_VERSION

LABEL org.opencontainers.image.source="https://github.com/MBasala/debisimpp" \
      org.opencontainers.image.licenses="GPL-3.0-only" \
      debisim2.cuda-version="${CUDA_VERSION}"

ENV DEBIAN_FRONTEND=noninteractive

# Create non-root user
RUN useradd -m -s /bin/bash debisim

# Minimal runtime dependencies (no uv, no pip, no -dev)
# The torch wheels bundle their own CUDA runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the fully-built venv (debisim2 and its data are installed in it)
COPY --from=deps-builder --chown=debisim:debisim /app/.venv /app/.venv

# Files looked up relative to the working directory; pyproject.toml carries
# the pytest configuration for tests/.
COPY --chown=debisim:debisim pyproject.toml LICENSE /app/
COPY --chown=debisim:debisim configs/ /app/configs/
COPY --chown=debisim:debisim tests/ /app/tests/
COPY --chown=debisim:debisim benchmarks/ /app/benchmarks/

# Results directory
RUN mkdir -p /app/results && chown debisim:debisim /app/results

USER debisim

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["debisim2"]
CMD ["--config", "configs/config_calibration_phantom_dect.py", \
     "--sim_dir", "results/calibration_phantom/", \
     "--num_bags", "1"]
