# Tymczasowy obraz benchmarkowy dla llama.cpp (GTX 960, CUDA 12.4.1, SM 5.2).
# Na serwerze budowany poleceniem: docker build -t llamacpp-bench llamacpp/
# Po zakończeniu testów obraz należy usunąć: docker rmi llamacpp-bench

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build

ARG LLAMA_REF=master

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git \
        cmake \
        build-essential \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

RUN git clone https://github.com/ggml-org/llama.cpp /src/llama.cpp \
    && cd /src/llama.cpp \
    && git checkout "${LLAMA_REF}"

WORKDIR /src/llama.cpp

# Tworzymy symlink libcuda.so.1 w stubs, aby linkowanie llama-bench i llama-server
# powiodło się w środowisku build bez zamontowanego sterownika GPU.
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 \
    && cmake -B build \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=52 \
        -DLLAMA_CURL=OFF \
        -DCMAKE_BUILD_TYPE=Release \
    && LD_LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
        cmake --build build -j4 --target llama-bench llama-server \
    && mkdir -p /out \
    && git rev-parse HEAD > /out/LLAMA_COMMIT

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=build /src/llama.cpp/build/bin/llama-bench /app/llama-bench
COPY --from=build /src/llama.cpp/build/bin/llama-server /app/llama-server
COPY --from=build /src/llama.cpp/build/bin/*.so* /app/
COPY --from=build /out/LLAMA_COMMIT /out/LLAMA_COMMIT
COPY --from=build /out/LLAMA_COMMIT /app/LLAMA_COMMIT

ENV LD_LIBRARY_PATH=/app
ENV PATH="/app:${PATH}"

ENTRYPOINT []
