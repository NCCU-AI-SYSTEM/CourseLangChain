# syntax=docker/dockerfile:1.17-labs
ARG BASE_IMAGE=python:3.13-slim

# The only place the uv version is written; the stages below copy or mount it from here.
FROM ghcr.io/astral-sh/uv:0.13.15 AS uv

FROM $BASE_IMAGE AS base

ARG DEBIAN_FRONTEND=noninteractive
ARG PROJECT_PATH
ARG NONROOT_USERNAME=user

# python
ENV PYTHONUNBUFFERED=1 \
    \
    # pip
    PIP_NO_CACHE_DIR=off \
    PIP_DISABLE_PIP_VERSION_CHECK=on \
    PIP_DEFAULT_TIMEOUT=100 \
    \
    # paths
    # this is where our requirements + virtual environment will live
    VENV_PATH="${PROJECT_PATH}/.venv"

# prepend venv to path
ENV PATH="$VENV_PATH/bin:$PATH"

ARG DEBIAN_FRONTEND=noninteractive
ARG PROJECT_PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

#################################################################################

FROM base AS dev
ARG DEBIAN_FRONTEND=noninteractive
    # Copy from the cache instead of linking since it's a mounted volume
ENV UV_LINK_MODE=copy \
    # uv
    UV_CACHE_DIR="/root/.cache/uv"

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update \
    && apt-get install --no-install-recommends -y \
        # useful tools
        git vim wget curl ca-certificates build-essential tmux

COPY --from=uv /uv /uvx /bin/

WORKDIR ${PROJECT_PATH}

CMD ["sleep", "infinity"]

################################################################################

FROM base AS prod-prepare

ARG DEBIAN_FRONTEND=noninteractive
ARG NONROOT_USERNAME
# uid/gid of the user that owns the files in the image. A deployment can pick a uid that has
# no account on the host, so image layers are not charged to a real user's disk quota.
ARG APP_UID=1000

    # Copy from the cache instead of linking since it's a mounted volume
ENV UV_LINK_MODE=copy \
    # uv
    UV_CACHE_DIR="/home/${NONROOT_USERNAME}/.cache/uv"

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt update \
    && apt install -y --no-install-recommends \
        build-essential

RUN groupadd -g ${APP_UID} ${NONROOT_USERNAME} \
    && useradd -ms /bin/bash -u ${APP_UID} -g ${APP_UID} ${NONROOT_USERNAME}
USER ${NONROOT_USERNAME}
WORKDIR ${PROJECT_PATH}

# RUN --mount=type=secret,id=GIT_AUTH_TOKEN,required=true,uid=1000,gid=1000 \
#     gh auth login --with-token < /run/secrets/GIT_AUTH_TOKEN
# RUN gh auth setup-git

# RUN --mount=from=uv,source=/uv,target=/bin/uv \
#     --mount=from=mikefarah/yq:latest,source=/usr/bin/yq,target=/bin/yq \
#     --mount=type=cache,target=/opt/conda/pkgs \
#     --mount=type=bind,source=environment.yml,target=${PROJECT_PATH}/environment.yml \
    # uv venv --python python3.12 && \
    # yq '.dependencies[] | (select(type=="!!str") // .pip[])' environment.yml \
    #     | sed -E 's/(==|=).*//' \
    #     | grep -v '^_' \
    #     # | grep -vE '^_|^lib|^blas|^cpuonly|^mkl|^ld_impl|^ffmpeg|^icu|^openssl|^python_abi|^tbb|^tk|^lz4-c|^lzma|^xz|^aws' \
    #     | grep -E '^(aiohttp|attrs|anyio|click|colorama|dataclasses-json|datasets|dill|filelock|huggingface_hub|...)$' \
    #     # | tr '\n' ' ' \
    #     | xargs uv pip install --no-cache-dir

# --mount=from=ghcr.io/mamba-org/micromamba:latest,source=/usr/bin/micromamba,target=/bin/mamba \
        # --prefer-binary --find-links https://conda.anaconda.org/conda-forge/win-64/ --find-links https://conda.anaconda.org/conda-forge/noarch/ \
         #   && \
# RUN --mount=from=ghcr.io/mamba-org/micromamba:latest,source=/usr/bin/micromamba,target=/bin/mamba \
#     --mount=type=cache,target=/opt/conda/pkgs \
#     --mount=type=bind,source=environment.yml,target=${PROJECT_PATH}/environment.yml \
#     mamba env create -p ${VENV_PATH} -f ${PROJECT_PATH}/environment.yml --no-pin

# uv is pinned (not :latest): a new uv release changes the image digest and invalidates the
# dependency layer, which then reinstalls torch and copies the 5.6 GB venv again (about 3 minutes
# per deploy). Bump the version on purpose, together with a lock refresh if needed.
# The dependency layers below depend only on pyproject.toml, uv.lock and TORCH_CUDA: nothing from
# the build context is copied into this stage, so editing any other file keeps the venv cached.
# The project is not a package (no build-system), so there is no second sync to install it.
    # uv itself
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    # Project files
    --mount=type=bind,source=pyproject.toml,target=${PROJECT_PATH}/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=${PROJECT_PATH}/uv.lock \
    # uv download cache (keeps wheels across rebuilds when the lock changes)
    --mount=type=cache,target=${UV_CACHE_DIR},uid=${APP_UID},gid=${APP_UID} \
    # If there are projects need ssh access
    # --mount=type=ssh \
    uv sync --locked --no-install-project --no-install-workspace --no-dev

# Optional CUDA build of torch. Empty TORCH_CUDA keeps the torch that uv.lock resolves.
# TORCH_CUDA=cu130 reinstalls the same torch/torchvision version from PyTorch's cu130 index
# (RTX 50 series is sm_120 and needs CUDA 12.8 or newer). Versions come from what uv just
# installed, so they follow uv.lock.
ARG TORCH_CUDA=""
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=${UV_CACHE_DIR},uid=${APP_UID},gid=${APP_UID} \
    if [ -n "$TORCH_CUDA" ]; then \
      TV=$(${VENV_PATH}/bin/python -c "import torch; print(torch.__version__.split('+')[0])") && \
      VV=$(${VENV_PATH}/bin/python -c "import torchvision; print(torchvision.__version__.split('+')[0])") && \
      uv pip install --python ${VENV_PATH}/bin/python \
        --reinstall-package torch --reinstall-package torchvision \
        --index "https://download.pytorch.org/whl/${TORCH_CUDA}" --default-index https://pypi.org/simple \
        "torch==${TV}+${TORCH_CUDA}" "torchvision==${VV}+${TORCH_CUDA}"; \
    fi

# for compatibility with prod stage COPY when uv is using python from /usr/bin
RUN mkdir -p /home/${NONROOT_USERNAME}/.local/share/uv/python

#################################################################################

FROM base AS prod
ARG DEBIAN_FRONTEND=noninteractive
ARG NONROOT_USERNAME
ARG APP_UID=1000

# psql: ops.deploy imports a data release by streaming it through psql. The release is
# dumped by pg_dump 18 and starts with \restrict, which needs psql 17.6 or newer.
RUN apt-get update \
    && apt-get install -y --no-install-recommends postgresql-client \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd -g ${APP_UID} ${NONROOT_USERNAME} \
    && useradd -ms /bin/bash -u ${APP_UID} -g ${APP_UID} ${NONROOT_USERNAME}
USER ${NONROOT_USERNAME}


WORKDIR ${PROJECT_PATH}

RUN chown ${NONROOT_USERNAME}:${NONROOT_USERNAME} ${PROJECT_PATH}

COPY --chown=${NONROOT_USERNAME}:${NONROOT_USERNAME} --from=prod-prepare /home/${NONROOT_USERNAME}/.local/share/uv/python /home/${NONROOT_USERNAME}/.local/share/uv/python
COPY --chown=${NONROOT_USERNAME}:${NONROOT_USERNAME} --from=prod-prepare ${VENV_PATH} ${VENV_PATH}

USER ${NONROOT_USERNAME}

COPY --exclude=.devcontainer/ --chown=${NONROOT_USERNAME}:${NONROOT_USERNAME} . .

CMD ["python", "main.py"]
