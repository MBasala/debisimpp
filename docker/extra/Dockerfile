# Main image plus the local examples/ directory (custom shapes, STL pools).
# Build context: repository root, after building or pulling the main image.
ARG CUDA_VERSION=12.8.1

FROM fly0ut/debisim2p5:cuda${CUDA_VERSION} AS base

USER root
RUN apt-get update && apt-get install -y --no-install-recommends rsync \
    && rm -rf /var/lib/apt/lists/*
USER debisim

COPY --chown=debisim:debisim examples/ /app/examples

ENTRYPOINT ["debisim2"]
CMD ["--config", "configs/config_runpod_threat_demo.py", \
     "--sim_dir", "results/threat_demo", \
     "--num_bags", "1", \
     "--compress_dicom"]
