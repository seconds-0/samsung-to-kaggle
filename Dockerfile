###########
# Builder #
###########
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel AS builder

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential \
      curl \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/trm

# Preinstall build tooling and refresh pip
RUN python -m pip install -U pip wheel setuptools

# Copy only files needed to compute dependency graph first (better cache)
COPY pyproject.toml README.md requirements.runtime.txt ./

# Pre-build third-party wheels (excluding torch/torchvision/torchaudio)
RUN --mount=type=cache,target=/root/.cache/pip \
    pip wheel --wheel-dir=/wheels -r requirements.runtime.txt

# Copy source to build our wheel (pure python)
COPY trm_repo trm_repo
COPY kaggle_trm_code kaggle_trm_code

# Build a wheel for the project itself
RUN --mount=type=cache,target=/root/.cache/pip \
    pip wheel --wheel-dir=/wheels .

# Attempt to build adam-atan2 against CUDA toolchain; ignore if it fails
ENV TORCH_CUDA_ARCH_LIST="9.0"
ENV FORCE_CUDA=1
RUN --mount=type=cache,target=/root/.cache/pip \
    (pip wheel --wheel-dir=/wheels --no-build-isolation adam-atan2 || \
     echo "adam-atan2 build failed; runtime will fall back to Adam")

############
# Runtime  #
############
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime AS runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WANDB_MODE=disabled \
    WANDB_DISABLED=true

WORKDIR /workspace/trm

# Install only prebuilt wheels from builder (keeps image small)
COPY --from=builder /wheels /wheels
COPY requirements.runtime.txt ./
RUN pip install --no-index --find-links=/wheels -r requirements.runtime.txt && \
    pip install --no-index --find-links=/wheels trm-arc2-kaggle || \
    pip install --no-index --find-links=/wheels /wheels/trm_arc2_kaggle-*.whl && \
    (pip install --no-index --find-links=/wheels adam-atan2 || true) && \
    rm -rf /wheels

# Provide source tree for direct script invocation paths used by jobs
COPY trm_repo trm_repo
COPY kaggle_trm_code kaggle_trm_code

# Default command (overridden by Job YAML)
CMD ["bash"]
