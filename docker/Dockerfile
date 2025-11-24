# SABRE Docker Container
# Secure environment for AI alignment experiments

# =============================================================================
# Build Stage
# =============================================================================
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN pip install --no-cache-dir build

# Copy source files needed for build
COPY pyproject.toml README.md ./
COPY src/ src/

# Build wheel
RUN python -m build --wheel

# =============================================================================
# Runtime Stage
# =============================================================================
FROM python:3.11-slim AS runtime

# Security: Create non-root user
RUN useradd --create-home --shell /bin/bash sabre

WORKDIR /app

# Install the built package and dependencies
COPY --from=builder /build/dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl

# Copy only necessary runtime files (scenarios for experiments)
COPY --chown=sabre:sabre configs/scenarios/ configs/scenarios/

# Create results directory (will be volume mounted)
RUN mkdir -p /results && chown sabre:sabre /results

# Security: Switch to non-root user
USER sabre

# Default command (CLI will be added in Phase 3)
CMD ["python", "-c", "print('SABRE container ready. Use: python -m sabre.simulator ...')"]
