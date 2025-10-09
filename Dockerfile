# Use CUDA 12.1 base (matches existing inline script)
# Alternative: nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04 (CUDA 12.8)
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

# Layer 1: System packages (slow to change)
RUN apt-get update && DEBIAN_FRONTEND=noninteractive \
    apt-get install -y --no-install-recommends \
    git \
    build-essential \
    libssl-dev \
    tmux \
    ripgrep \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/trm

# Layer 2: Install uv (Python package manager)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    mv ~/.local/bin/uv /usr/local/bin/uv

# Layer 3: Application code and Python dependencies
# Copy repository and install project with dependencies in editable mode
COPY . .
ENV UV_LINK_MODE=copy
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -e .

# Attempt to build adam-atan2 with H200/H100 arch (SM90)
# Fallback to Adam if build fails (already handled in code)
ENV TORCH_CUDA_ARCH_LIST="9.0"
ENV FORCE_CUDA=1
RUN --mount=type=cache,target=/root/.cache/pip \
    uv pip install --system --no-cache-dir --no-build-isolation adam-atan2 || \
    echo "adam-atan2 build failed, will use fallback Adam optimizer"

# Set environment defaults
ENV PYTHONUNBUFFERED=1
ENV WANDB_MODE=disabled
ENV WANDB_DISABLED=true

# Default command (overridden by Job YAML)
CMD ["bash"]
