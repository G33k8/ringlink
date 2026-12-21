FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      g++ cmake make libgtest-dev iproute2 iperf3 iputils-ping python3-pip \
    && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch: the Gloo baseline and (from M4) the ringlink backend.
# Pinned so results and the C++ backend ABI stay reproducible.
RUN pip3 install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
# Headers for building the PyTorch extension (own layer: keeps the torch
# download above cached).
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /ringlink
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY bench bench
COPY tests tests
COPY scripts scripts
COPY setup.py ./
COPY python python
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF && cmake --build build -j \
    && pip3 install --no-cache-dir --no-build-isolation .
