# Image for the recorded runs in benchmarks/results.
# Build from the repository root:
#   docker build -f benchmarks/Dockerfile -t rightthreads-bench .
FROM python:3.12-slim

# LightGBM's wheel needs the system OpenMP runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY benchmarks/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --root-user-action=ignore -r /tmp/requirements.txt

COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
RUN pip install --no-cache-dir --root-user-action=ignore /src

COPY benchmarks /bench
WORKDIR /bench
