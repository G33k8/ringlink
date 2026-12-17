FROM ubuntu:22.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      g++ cmake make libgtest-dev iproute2 iperf3 iputils-ping \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /ringlink
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY bench bench
COPY tests tests
COPY scripts scripts
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF && cmake --build build -j
