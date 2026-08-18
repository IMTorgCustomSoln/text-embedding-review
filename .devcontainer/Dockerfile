FROM python:3.11-slim

# Copy the uv binary directly from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /workspace

# Install curl AND Java (default-jre)
RUN apt-get update && apt-get install -y \
    curl \
    default-jre \
    && rm -rf /var/lib/apt/lists/*

# Copy project files needed for dependency resolution
COPY pyproject.toml uv.lock* ./

# Read dependencies directly from pyproject.toml without forcing a package build
#RUN uv pip install --system --no-cache -r pyproject.toml
