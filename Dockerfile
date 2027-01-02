# syntax=docker/dockerfile:1
# Mistral 5 Nano 95B (SM 12.1a / NVIDIA DGX Spark GB10) — 100% Native Weights
# Compatible with both Docker (--gpus all) and Podman (--device nvidia.com/gpu=all).

ARG BUILD_IMAGE=nvidia/cuda:13.0.2-devel-ubuntu24.04
ARG RUNTIME_IMAGE=nvidia/cuda:13.0.2-runtime-ubuntu24.04

FROM ${BUILD_IMAGE} AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda

RUN if ! command -v make >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1; then \
        apt-get update && \
        apt-get install -y --no-install-recommends build-essential python3 && \
        rm -rf /var/lib/apt/lists/*; \
    fi

WORKDIR /src
COPY Makefile ./
COPY src ./src
COPY tests ./tests

ARG BUILD_JOBS=8
ARG STRICT_SPILL_GATE=1
RUN make -j"${BUILD_JOBS}" CUDA_HOME="${CUDA_HOME}" \
        ENABLE_QWEN4=0 ENABLE_INKLING2=0 ENABLE_GLIMMER=0 ENABLE_M5=1 \
        LDFLAGS="-L${CUDA_HOME}/lib64 -Xlinker -rpath,${CUDA_HOME}/lib64 -lcublasLt -lcublas -lpthread" \
        build/sparkles_server build/m5_engine build/sparkles && \
    python3 tests/check_m5_ptx.py && \
    if [ "${STRICT_SPILL_GATE}" = "1" ]; then \
        python3 -c 'import re, subprocess; \
          [(_ for _ in ()).throw(SystemExit(f"spill/stack in {b}")) for b in ("build/sparkles_server", "build/m5_engine") \
           if any(int(s) or int(l) for s, l in re.findall(r"STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", \
           subprocess.check_output(["/usr/local/cuda/bin/cuobjdump", "--dump-resource-usage", b], text=True)))] ; \
          print("PASS container sm_121a binaries: STACK=LOCAL=0")'; \
    fi

FROM ${RUNTIME_IMAGE} AS runtime

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    XDG_RUNTIME_DIR=/tmp \
    TMPDIR=/tmp

COPY --from=builder /src/build/sparkles_server /usr/local/bin/sparkles_server
COPY --from=builder /src/build/m5_engine /usr/local/bin/m5_engine
COPY --from=builder /src/build/sparkles /usr/local/bin/sparkles
COPY LICENSE NOTICE /usr/share/licenses/mistral5-nano-gb10/

EXPOSE 8080

ENTRYPOINT ["/usr/local/bin/sparkles_server"]
CMD ["--arch", "m5", "--host", "0.0.0.0", "--port", "8080", "--dense-mode", "fp8", "--model", "/models/NemoChonk-Nano-95B-A7B-Preview"]
