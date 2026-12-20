# syntax=docker/dockerfile:1
#
# Official FastMapper images. Build from the repository root.
#
#   docker build -f docker/Dockerfile -t fastmapper:cpu .
#   docker build -f docker/Dockerfile --target openfe -t fastmapper:openfe .
#   docker build -f docker/Dockerfile --target cufep \
#       --build-arg CUFEP_IMAGE=cufep:9a7fbe9 -t fastmapper:cufep .
#
#   docker run --rm --init -u "$(id -u):$(id -g)" -v "$PWD":/work fastmapper:cpu \
#       fastmapper --csv ligands.csv --reference reference.sdf --pdb protein.pdb \
#       --out results/run01
#
# Targets:
#   cpu     Pose transfer and network planning on CPU. The default target.
#           linux/amd64 and linux/arm64.
#   openfe  The OpenFE 1.13.0 environment, for `fastmapper-fep prepare --engine openfe`
#           and the production launchers it writes. linux/amd64 only.
#   cufep   FastMapper on top of an official cuFEP image that was built locally
#           (CUFEP_IMAGE). cuFEP itself is not changed, and its packages are those of
#           that image. The default names the image of the cuFEP revision the checks
#           ran on. linux/amd64 only.
# The GPU search with nvMolKit is in none of them. See docs/gpu.md.
#
# Every package comes from a lock with checksums (docker/requirements-cpu.lock,
# docker/conda-linux-64-openfe.lock, or the cuFEP image), so a rebuild cannot change one.
# FastMapper is installed without its requirements of pip on top of them.
#
# The images have no entrypoint. Name the command as on the host: fastmapper,
# fastmapper-fep, or a run.sh. Mount the working folder at /work and give --out as a
# new folder below it. The output cannot be the mount point or the working directory.

ARG PYTHON_IMAGE=python:3.12-slim-trixie
ARG UBUNTU_IMAGE=ubuntu:24.04
# The image of cuFEP 9a7fbe9896a4dcee34b9a0a01d0c9c5dc7a8f7ba, built from that revision.
# Its Dockerfile installs an explicit lock. The one of cuFEP main resolves its packages.
ARG CUFEP_IMAGE=cufep:9a7fbe9

# === the wheel, built once for every target =====================================
FROM ${PYTHON_IMAGE} AS wheel

COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
RUN pip wheel --no-cache-dir --no-deps -w /dist /src

# === OpenFE =====================================================================
FROM ${UBUNTU_IMAGE} AS openfe

ARG TARGETARCH
ARG MICROMAMBA_VERSION=2.10.0

# The lock and micromamba below are linux-64. Stop on another architecture with the
# reason, before an x86-64 program fails to start there.
RUN if [ "${TARGETARCH}" != "amd64" ]; then \
      echo "The openfe target is linux/amd64 only: docker/conda-linux-64-openfe.lock" \
           "holds linux-64 packages. Build and run it with --platform linux/amd64." >&2; \
      exit 1; \
    fi

ENV DEBIAN_FRONTEND=noninteractive \
    MAMBA_ROOT_PREFIX=/opt/conda \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update -qq \
 && apt-get install -y --no-install-recommends ca-certificates curl bzip2 \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL "https://micro.mamba.pm/api/micromamba/linux-64/${MICROMAMBA_VERSION}" \
  | tar -xj -C /usr/local bin/micromamba

# Exactly the packages of the lock, each checked against its checksum. Nothing is
# resolved here. docker/environment-openfe.yml names what the lock was resolved from.
COPY docker/conda-linux-64-openfe.lock /tmp/conda-linux-64-openfe.lock
RUN micromamba create -y -n fastmapper-openfe -f /tmp/conda-linux-64-openfe.lock \
 && micromamba clean -a -y

RUN --mount=type=bind,from=wheel,source=/dist,target=/dist \
    /opt/conda/envs/fastmapper-openfe/bin/python -m pip install --no-deps /dist/*.whl
COPY LICENSE /licenses/FastMapper-LICENSE

# A world-writable home so the image works with `--user $(id -u):$(id -g)`.
# The environment is used without `conda activate`. PATH, CONDA_PREFIX and AMBERHOME are
# what fastmapper-fep gives an engine interpreter. AMBERHOME and MKL_INTERFACE_LAYER are
# the values the activation scripts of AmberTools and of the MKL build of BLAS set.
# The NVIDIA variables only matter for production with `--gpus all`.
RUN mkdir -p /home/fastmapper /work && chmod 1777 /home/fastmapper /work
ENV HOME=/home/fastmapper \
    PATH=/opt/conda/envs/fastmapper-openfe/bin:${PATH} \
    CONDA_PREFIX=/opt/conda/envs/fastmapper-openfe \
    AMBERHOME=/opt/conda/envs/fastmapper-openfe \
    MKL_INTERFACE_LAYER=LP64,GNU \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    MPLBACKEND=Agg

# The build fails here if the environment lacks what fastmapper-fep asks of it.
# It runs in a home of its own, so that nothing of root is left in the home of the image.
RUN HOME=/tmp/check python -c "from fastmapper.fep import _check_environment as check; check('openfe')" \
 && rm -rf /tmp/check

LABEL org.opencontainers.image.title="FastMapper with OpenFE" \
      org.opencontainers.image.source="https://github.com/ytworks/FastMapper" \
      org.opencontainers.image.licenses="Apache-2.0"

USER 1000:1000
WORKDIR /work
CMD ["fastmapper-fep", "--help"]

# === cuFEP ======================================================================
# The cuFEP image already holds RDKit, NumPy, SciPy, NetworkX, PDBFixer, AmberTools,
# Kartograf and LOMAP. Its entrypoint would pass every command to cufep.
FROM ${CUFEP_IMAGE} AS cufep

USER root
RUN --mount=type=bind,from=wheel,source=/dist,target=/dist \
    /opt/conda/envs/cufep/bin/python -m pip install --no-deps /dist/*.whl
COPY LICENSE /licenses/FastMapper-LICENSE
# The build fails here if the cuFEP image lacks what fastmapper-fep asks of it,
# such as an image from before cuFEP had relative binding free energies.
# It runs in a home of its own, so that nothing of root is left in the home of the image.
RUN HOME=/tmp/check python -c "from fastmapper.fep import _check_environment as check; check('cufep')" \
 && rm -rf /tmp/check

LABEL org.opencontainers.image.title="FastMapper with cuFEP" \
      org.opencontainers.image.source="https://github.com/ytworks/FastMapper"

USER 1000:1000
WORKDIR /work
ENTRYPOINT []
CMD ["fastmapper-fep", "--help"]

# === CPU, the default target ====================================================
FROM ${PYTHON_IMAGE} AS cpu

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

COPY docker/requirements-cpu.lock /tmp/requirements-cpu.lock
RUN pip install --require-hashes --only-binary :all: -r /tmp/requirements-cpu.lock

RUN --mount=type=bind,from=wheel,source=/dist,target=/dist \
    pip install --no-deps /dist/*.whl
COPY LICENSE /licenses/FastMapper-LICENSE

# A world-writable home so the image works with `--user $(id -u):$(id -g)`.
RUN mkdir -p /home/fastmapper /work && chmod 1777 /home/fastmapper /work
ENV HOME=/home/fastmapper

LABEL org.opencontainers.image.title="FastMapper" \
      org.opencontainers.image.source="https://github.com/ytworks/FastMapper" \
      org.opencontainers.image.licenses="Apache-2.0"

USER 1000:1000
WORKDIR /work
CMD ["fastmapper", "--help"]
