# Strata-gfx906-Gemini (v0.2.36.1 / Engine 0.1.88 One-Engine + NemoChonk) for AMD gfx906 (MI50 16/32 GB, MI60, Radeon VII / Pro VII)
# Stage 1: mixa3607/rocm-gfx906:7.14-complete (HIP 7.14 + Clang 23 + gfx906 rocBLAS 5.5)
# Stage 2: ultra-slim Ubuntu 24.04 runtime (~0.7-0.9 GB compressed) shipping BOTH strata & strata-inkling.

ARG ROCM_IMAGE=docker.io/mixa3607/rocm-gfx906:7.14-complete

# ---- Stage 1: build strata, strata-inkling, engine tools & vision encoders
FROM ${ROCM_IMAGE} AS build
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm CMAKE_PREFIX_PATH=/opt/rocm
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN python3 -m venv /buildenv && \
    /buildenv/bin/pip install --no-cache-dir -r terminal/requirements.txt -r terminal/requirements-build.txt
ENV PATH=/buildenv/bin:$PATH

ARG CMAKE_HIP_FLAGS=
ARG STRATA_PORTABLE=ON
ARG ENGINE_TOOLS="strata-concurrent strata-dequant strata-device strata-gguf strata-load strata-overlap strata-plan strata-q36ref strata-topo tune_rocblas"

RUN set -e; \
    LLVM_BIN="$ROCM_PATH/llvm/bin"; \
    if [ ! -x "$LLVM_BIN/clang++" ] && [ -x "$ROCM_PATH/lib/llvm/bin/clang++" ]; then LLVM_BIN="$ROCM_PATH/lib/llvm/bin"; fi; \
    GGML_PORT_FLAGS="-DGGML_NATIVE=ON"; \
    if [ "${STRATA_PORTABLE}" = "ON" ]; then \
      GGML_PORT_FLAGS="-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"; \
    fi; \
    cmake -G Ninja -S engine -B build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
      -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF \
      -DGPU_TARGETS=gfx906 -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_HIP_ARCHS=gfx906 \
      "-DCMAKE_HIP_FLAGS=${CMAKE_HIP_FLAGS}" \
      -DCMAKE_C_COMPILER="$LLVM_BIN/clang" \
      -DCMAKE_CXX_COMPILER="$LLVM_BIN/clang++" \
      -DCMAKE_HIP_COMPILER="$LLVM_BIN/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE="${STRATA_PORTABLE}" ${GGML_PORT_FLAGS}; \
    TARGETS="strata strata-inkling"; \
    for t in ${ENGINE_TOOLS}; do \
      if grep -q "^build ${t}:" build/build.ninja; then TARGETS="${TARGETS} ${t}"; fi; \
    done; \
    cmake --build build --target ${TARGETS} -j "$(nproc)"

RUN set -e; \
    LLVM_BIN="$ROCM_PATH/llvm/bin"; \
    if [ ! -x "$LLVM_BIN/clang++" ] && [ -x "$ROCM_PATH/lib/llvm/bin/clang++" ]; then LLVM_BIN="$ROCM_PATH/lib/llvm/bin"; fi; \
    cmake -G Ninja -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
      -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q4S=ON \
      -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF \
      -DGPU_TARGETS=gfx906 -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_HIP_ARCHS=gfx906 \
      "-DCMAKE_HIP_FLAGS=${CMAKE_HIP_FLAGS}" \
      -DCMAKE_C_COMPILER="$LLVM_BIN/clang" \
      -DCMAKE_CXX_COMPILER="$LLVM_BIN/clang++" \
      -DCMAKE_HIP_COMPILER="$LLVM_BIN/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
      -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE="${STRATA_PORTABLE}"; \
    cmake --build build-q4lite --target strata -j "$(nproc)"

RUN set -e; \
    LLVM_BIN="$ROCM_PATH/llvm/bin"; \
    if [ ! -x "$LLVM_BIN/clang++" ] && [ -x "$ROCM_PATH/lib/llvm/bin/clang++" ]; then LLVM_BIN="$ROCM_PATH/lib/llvm/bin"; fi; \
    cmake -G Ninja -S engine/src/nemochonk/hip -B build-nemochonk -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$ROCM_PATH" \
      -DNC_HIP_ARCH=gfx906 \
      -DCMAKE_C_COMPILER="$LLVM_BIN/clang" \
      -DCMAKE_CXX_COMPILER="$LLVM_BIN/clang++" \
      -DCMAKE_HIP_COMPILER="$LLVM_BIN/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH"; \
    cmake --build build-nemochonk --target ncx -j "$(nproc)"

RUN set -e; \
    if [ -f terminal/tools/vision/CMakeLists.txt ]; then \
      LLVM_BIN="$ROCM_PATH/llvm/bin"; \
      if [ ! -x "$LLVM_BIN/clang++" ] && [ -x "$ROCM_PATH/lib/llvm/bin/clang++" ]; then LLVM_BIN="$ROCM_PATH/lib/llvm/bin"; fi; \
      cmake -G Ninja -S terminal/tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$LLVM_BIN/clang" \
        -DCMAKE_CXX_COMPILER="$LLVM_BIN/clang++" \
        -DSTRATA_VISION_CUDA=OFF -DSTRATA_PORTABLE="${STRATA_PORTABLE}"; \
      cmake --build build-vision --target strata-vision -j "$(nproc)"; \
      cmake -G Ninja -S terminal/tools/vision -B build-vision-hip -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$LLVM_BIN/clang" \
        -DCMAKE_CXX_COMPILER="$LLVM_BIN/clang++" \
        -DCMAKE_HIP_COMPILER="$LLVM_BIN/clang++" \
        -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
        -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DGPU_TARGETS=gfx906 -DCMAKE_HIP_ARCHITECTURES=gfx906 \
        "-DCMAKE_HIP_FLAGS=-DHIPBLAS_V2 ${CMAKE_HIP_FLAGS}" \
        -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx906 \
        -DSTRATA_PORTABLE="${STRATA_PORTABLE}"; \
      cmake --build build-vision-hip --target strata-vision -j "$(nproc)"; \
    fi

# Stage outputs + extract ONLY gfx906 ROCm runtime .so & Tensile library (~110 MB on ROCm 7.14!)
# (NEVER strip HIP binaries: preserves .hip_fatbin sections)
RUN set -e; \
    mkdir -p /out/bin /out/opt/docs /out/opt/tuning-defaults /out/rocm/lib/rocblas/library; \
    cp build/strata /out/bin/strata; \
    cp build/src/inkling2/strata-inkling /out/bin/strata-inkling; \
    cp build-q4lite/strata /out/bin/strata-q4-gguf; \
    ln -sf strata-q4-gguf /out/bin/strata-q4; \
    cp build-nemochonk/strata-nemochonk /out/bin/strata-nemochonk; \
    for t in ${ENGINE_TOOLS}; do \
      if [ -f "build/$t" ]; then cp "build/$t" /out/bin/; fi; \
    done; \
    if [ -f build-vision/bin/strata-vision ]; then cp build-vision/bin/strata-vision /out/bin/; fi; \
    if [ -f build-vision-hip/bin/strata-vision-hip ]; then cp build-vision-hip/bin/strata-vision-hip /out/bin/; \
    elif [ -f build-vision-hip/bin/strata-vision ]; then cp build-vision-hip/bin/strata-vision /out/bin/strata-vision-hip; fi; \
    for d in terminal/serve terminal/tools terminal/data terminal/ref terminal/strata_control terminal/strata_cli; do \
      if [ -d "$d" ]; then cp -a "$d" /out/opt/; fi; \
    done; \
    if [ -d tools/packaging ]; then cp -a tools/packaging /out/opt/packaging; fi; \
    if [ -d engine/third_party ]; then cp -a engine/third_party /out/opt/third_party; fi; \
    cp terminal/setup.py terminal/strata.py LICENSE README.md /out/opt/; \
    cp terminal/requirements*.txt /out/opt/; \
    if [ -f docs/GFX906_OPTIMIZATION.md ]; then cp docs/GFX906_OPTIMIZATION.md /out/opt/docs/; fi; \
    if [ -d tools/docker/gfx906/tuning-defaults ]; then cp -a tools/docker/gfx906/tuning-defaults/. /out/opt/tuning-defaults/; fi; \
    PORT_JSON="false"; \
    if [ "${STRATA_PORTABLE}" = "ON" ]; then PORT_JSON="true"; fi; \
    printf '{"source":"docker build (Strata-gfx906-Gemini)","backend":"hip","version":"0.1.88","archs":["gfx906"],"features":["strata_on_main","strata_vision"],"inkling2":true,"nemochonk":true,"q4_one_engine":true,"q4_lite_gguf":true,"portable":%s}\n' "${PORT_JSON}" > /out/bin/BUILD.json; \
    copy_so() { \
      src="$1"; [ -e "$src" ] || return 0; \
      real="$(readlink -f "$src")"; \
      br="$(basename "$real")"; \
      bs="$(basename "$src")"; \
      cp -n "$real" "/out/rocm/lib/${br}"; \
      if [ "${bs}" != "${br}" ]; then ln -sf "${br}" "/out/rocm/lib/${bs}"; fi; \
    }; \
    SEEDS="/out/bin/strata /out/bin/strata-inkling"; \
    for f in /out/bin/strata-* /out/bin/tune_rocblas; do [ -f "$f" ] && SEEDS="${SEEDS} $f"; done; \
    for d in "$ROCM_PATH/lib" "$ROCM_PATH/lib64" "$ROCM_PATH/llvm/lib" "$ROCM_PATH/lib/llvm/lib"; do \
      [ -d "$d" ] || continue; \
      for pat in 'librocblas.so*' 'libhipblas.so*' 'libamdhip64.so*' 'libhsa-runtime64.so*' 'libamd_comgr.so*' 'libhiprtc.so*' 'librocm_smi64.so*' 'libhsakmt.so*' 'librocprofiler-register.so*' 'libomp.so*'; do \
        for f in "$d"/$pat; do \
          [ -e "$f" ] || continue; \
          copy_so "$f"; \
          SEEDS="${SEEDS} $f"; \
        done; \
      done; \
    done; \
    for pass in 1 2; do \
      for dep in $(ldd ${SEEDS} 2>/dev/null | grep -o '/opt/rocm[^ ]*' | sort -u); do \
        copy_so "$dep"; \
        SEEDS="${SEEDS} $dep"; \
      done; \
    done; \
    for f in "$ROCM_PATH/lib/rocblas/library/"*; do \
      [ -e "$f" ] || continue; \
      bn="$(basename "$f")"; \
      case "$bn" in \
        *gfx906*) cp -a "$f" /out/rocm/lib/rocblas/library/ ;; \
        *gfx*) ;; \
        *) cp -a "$f" /out/rocm/lib/rocblas/library/ ;; \
      esac; \
    done; \
    du -sh /out/rocm/lib /out/rocm/lib/rocblas/library /out/bin

# ---- Stage 2: ultra-slim Ubuntu 24.04 runtime
FROM ubuntu:24.04
ARG STRATA_COMMIT=
ARG STRATA_VERSION=v2.5.0
ARG ROCM_IMAGE=docker.io/mixa3607/rocm-gfx906:7.14-complete
ENV DEBIAN_FRONTEND=noninteractive ROCM_PATH=/opt/rocm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates numactl python3 python3-venv tini \
    libnuma1 libdrm2 libdrm-amdgpu1 libelf1t64 libstdc++6 libgomp1 libtinfo6 libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/* /var/cache/apt/*

WORKDIR /opt/strata
COPY --from=build /out/rocm/ /opt/rocm/
COPY --from=build /out/opt/ /opt/strata/
COPY --from=build /out/bin/ /usr/local/bin/
COPY --from=build /src/tools/docker/gfx906/entrypoint.sh /usr/local/bin/strata-entrypoint.sh

RUN echo "/opt/rocm/lib" > /etc/ld.so.conf.d/rocm.conf && \
    if [ -e /opt/rocm/lib/libomp.so ]; then ln -sf /opt/rocm/lib/libomp.so /usr/local/lib/libomp.so; fi && \
    ldconfig

RUN set -e; \
    python3 -m venv /opt/strata/venv; \
    /opt/strata/venv/bin/pip install --no-cache-dir --disable-pip-version-check -r requirements.txt -r requirements-monitor.txt; \
    if [ -f requirements-nvfp4-local.txt ]; then \
      torch=$(sed -n 's/^torch==\([^;[:space:]]*\);[[:space:]]*python_version[[:space:]]*<[[:space:]]*"3\.14".*/\1/p' requirements-nvfp4-local.txt | head -n 1); \
      if [ -n "$torch" ]; then \
        /opt/strata/venv/bin/pip install --no-cache-dir --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu "torch==$torch"; \
      fi; \
      /opt/strata/venv/bin/pip install --no-cache-dir --disable-pip-version-check -r requirements-nvfp4-local.txt; \
    fi; \
    find /opt/strata -name __pycache__ -prune -exec rm -rf {} +

ENV PATH=/opt/strata/venv/bin:$PATH \
    PYTHONPATH=/opt/strata \
    PYTHONUNBUFFERED=1 \
    STRATA_GGUF_PY=/opt/strata/third_party/strata-gguf-py \
    STRATA_ROCBLAS_TUNING=/tuning \
    STRATA_AUTO_TUNE_ROCBLAS=defaults

# Build-time ldd verification on all binaries AND core ROCm runtime libraries
RUN set -e; \
    for f in /usr/local/bin/strata /usr/local/bin/strata-* /usr/local/bin/tune_rocblas /opt/rocm/lib/librocblas.so* /opt/rocm/lib/libamdhip64.so*; do \
      [ -f "$f" ] || continue; \
      head -c4 "$f" | grep -q ELF || continue; \
      if ldd "$f" | grep "not found"; then echo "MISSING LIBRARIES: $f"; exit 1; fi; \
    done; \
    python3 -c "import serve.server, serve.prometheus, textual, safetensors; print('Strata-gfx906-Gemini Ubuntu 24.04 + ROCm 7.14 slim runtime OK')"

VOLUME ["/models", "/data", "/config", "/cache", "/tuning"]
EXPOSE 8080

LABEL org.opencontainers.image.title="Strata gfx906 Gemini" \
      org.opencontainers.image.description="Strata v0.2.36.1 (Engine 0.1.88) slim Ubuntu 24.04 + ROCm 7.14 runtime for AMD gfx906 (MI50 16/32 GB, MI60, Radeon VII/Pro VII) - NemoChonk-Nano-95B-A7B, Qwen4-35B-A3B One-Engine, Qwen3.8-Flash-Next & Inkling-2-Mini" \
      org.opencontainers.image.source="https://github.com/QPhuGit/Strata-gfx906-Gemini" \
      org.opencontainers.image.revision="${STRATA_COMMIT}" \
      org.opencontainers.image.version="${STRATA_VERSION}" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.base.name="${ROCM_IMAGE}"

HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --retries=3 \
    CMD ["/opt/strata/venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4)"]

STOPSIGNAL SIGTERM
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/strata-entrypoint.sh"]
CMD ["--engine", "strata", "--config", "/config/active.json", "--host", "0.0.0.0", "--port", "8080"]
