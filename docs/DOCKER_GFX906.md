# Docker Guide for Strata-gfx906-Gemini (`qphu/strata-gfx906-gemini`)

Official container guide for running and manually building **Strata-gfx906-Gemini (`v0.2.23`)** on **AMD Vega 20 (`gfx906`)** GPUs:
- **Supported GPUs:** AMD Instinct MI50 16 GB / 32 GB, Instinct MI60 32 GB, Radeon VII, Radeon Pro VII.
- **Ships BOTH engines at 100% Bitwise Parity (`28/28` CTest PASS):**
  - `/usr/local/bin/strata` — **Qwen3.8-Flash-Next** (Wave 1 + Wave 2 bitwise-exact ports, `ROCm/rocBLAS#1529` preload fix; `60.4–69.0 tok/s (exact) / 71.1 peak (`STRATA_G906_FAST_RO=1`) (exact) / 71.1 peak (`STRATA_G906_FAST_RO=1`) (exact) / 71.1 peak (`STRATA_G906_FAST_RO=1`)` chat decode & `643.5–695.3 tok/s (exact) / 669.6–731.9 tok/s (`STRATA_G906_FAST_RO=1`) (exact) / 669.6–731.9 tok/s (`STRATA_G906_FAST_RO=1`) (exact) / 669.6–731.9 tok/s (`STRATA_G906_FAST_RO=1`)` 4K/16K prefill on MI50 32 GB).
  - `/usr/local/bin/strata-inkling` — **Inkling-2-Mini** (`SQ-20` / `SQ-15` / lossless `IQ3_S.gguf` + Wave64 `DFlash 2`, `3.0x` tiled `fdot2` FlashAttention, VRAM-aware `ink_auto_chunk`, Part A dynamic `rocBLAS` autotuner; `51.4–67.4 tok/s` decode & `567–633 ppts` @ 4K on MI50 32 GB).
  - `/usr/local/bin/tune_rocblas`, `/usr/local/bin/strata-vision`, `/usr/local/bin/strata-vision-hip`, and all `strata-*` engine tools.

---

## 1. Quick Start — Pull from Docker Hub (`qphu/strata-gfx906-gemini`)

### Host Prerequisites
- Linux kernel with working `amdgpu`, `/dev/kfd`, and `/dev/dri` (no host ROCm userspace required — ROCm 7.14 runtime (`librocblas 5.5` + `HIP 7.14`) on slim Ubuntu 24.04 (~481 MB compressed) is bundled inside the image).
- Docker Engine (`24.0+`) with your user in the `docker` group.

### 1.1 Pull & Verify GPU Inside Container
```bash
docker pull qphu/strata-gfx906-gemini:latest

docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  --entrypoint /usr/local/bin/strata-device \
  qphu/strata-gfx906-gemini:latest
```

### 1.2 Auto-Detect Local GPU NUMA Node (Portable Across 1P & 2P Servers)
Never hardcode NUMA Node 1 on single-socket systems (which only have Node 0). Detect the GPU's exact local NUMA node from Linux `sysfs` and pass Docker's native `--cpuset-cpus` and `--cpuset-mems` flags (no `--cap-add=SYS_NICE` needed):
```bash
GPU_NODE="$(cat /sys/class/drm/renderD128/device/numa_node 2>/dev/null || echo -1)"
NUMA_FLAGS=""
if [ "$GPU_NODE" -ge 0 ]; then
  GPU_CPUS="$(cat /sys/devices/system/node/node${GPU_NODE}/cpulist)"
  NUMA_FLAGS="--cpuset-cpus=${GPU_CPUS} --cpuset-mems=${GPU_NODE}"
fi
echo "Detected GPU NUMA flags: ${NUMA_FLAGS:-single-socket (none needed)}"
```
*(If you prefer calling `numactl` directly inside the container, also add `--cap-add=SYS_NICE` to `docker run`.)*

### 1.3 Serve Qwen3.8-Flash-Next (OpenAI-Compatible Server on `:8080`)
Ensure `/config/active.json` sets `"exe": "/usr/local/bin/strata"`. On 32 GB MI50/MI60, use `"--kv-resident", "16384"` and `"--vram-reserve-mib", "640"` to stay cleanly above the `512 MiB` ROCm driver paging threshold:
```bash
mkdir -p ./models ./data ./config ./tuning ./cache
docker run -d --name strata-qwen-gfx906 $NUMA_FLAGS \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 \
  -e STRATA_ROUTE_TAIL_SKIP=0 \
  -e STRATA_MULTI_BLOCK_ARGMAX=1 \
  -e STRATA_GR_UP_OCC=1 \
  -e STRATA_MMVQ_XLDS=4 \
  -e STRATA_MMVQ_Q6X4=1 \
  -e STRATA_HIP_PROMPT_F16=1 \
  -e STRATA_HC_MIX_H16=1 \
  -e STRATA_ROCBLAS_TUNING=/tuning \
  -e STRATA_AUTO_TUNE_ROCBLAS=defaults \
  -v "$PWD/models:/models:ro" \
  -v "$PWD/data:/data:ro" \
  -v "$PWD/config:/config:ro" \
  -v "$PWD/tuning:/tuning" \
  -v "$PWD/cache:/cache" \
  qphu/strata-gfx906-gemini:latest
```
*(Set `STRATA_HIP_PROMPT_F16=0` and `STRATA_HC_MIX_H16=0` if you require strict FP32 bitwise-identical prompt GEMMs instead of `+34–37%` faster FP16 prompt GEMMs.)*

### 1.4 First-Boot `rocBLAS` Auto-Tuning (`STRATA_AUTO_TUNE_ROCBLAS`)
`rocBLAS` tuning measures pure GPU HBM2 GEMMs via `hipEventElapsedTime` (unaffected by host CPU or RAM speed), **but optimal kernels depend on GPU CU count (`60` CU MI50/Radeon VII vs `64` CU MI60), TDP/clocks (`150W` vs `300W`), `sramecc`, and exact `rocBLAS` version**:
- `STRATA_AUTO_TUNE_ROCBLAS=defaults` *(default)*: Instant start — if `STRATA_HIP_PROMPT_F16=1` and `/tuning` is empty on ROCm 6.1.2, seeds `/tuning` with the verified 60-CU reference table.
- `STRATA_AUTO_TUNE_ROCBLAS=1` *(recommended for 64-CU MI60, 225W–300W cards, or custom `ROCM_IMAGE`)*: Automatically runs `tune_rocblas` **once** on first boot and caches the result in `/tuning`.
- `STRATA_AUTO_TUNE_ROCBLAS=0`: Disable auto-seeding / auto-tuning (use default rocBLAS kernels).

### 1.5 Run Inkling-2-Mini (`strata-inkling`) Directly
```bash
docker run --rm $NUMA_FLAGS \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --group-add render \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -e STRATA_ROCBLAS_TUNING=/opt/strata/tuning-defaults/gfx906-inkling-hss-5.5.0.txt \
  -v /mnt/nvme/models/inkling2mini:/models:ro \
  --entrypoint /usr/local/bin/strata-inkling \
  qphu/strata-gfx906-gemini:latest \
  --bench --draft off --native /models/strata/Inkling-2-Mini-SQ-20.strata --prompt-len 4096 --gen 32
```

---

## 2. Manual Docker Build Guide

Clone the repository and run `docker build` from the **repository root** (BuildKit automatically reads `tools/docker/gfx906/Dockerfile.dockerignore`):
```bash
git clone https://github.com/QPhuGit/Strata-gfx906-Gemini.git
cd Strata-gfx906-Gemini
```

### 2.1 Portable AVX2 Build (Recommended for Docker Hub / Multi-Machine Sharing)
Uses `STRATA_PORTABLE=ON` (`-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`) on official AMD `docker.io/mixa3607/rocm-gfx906:7.14-complete`, ensuring zero `SIGILL` across all x86-64 AVX2 CPUs:
```bash
DOCKER_BUILDKIT=1 docker build \
  -f tools/docker/gfx906/Dockerfile \
  --build-arg STRATA_COMMIT="$(git rev-parse HEAD)" \
  --build-arg STRATA_VERSION="v0.2.23-gfx906-gemini" \
  --build-arg STRATA_PORTABLE=ON \
  -t qphu/strata-gfx906-gemini:v0.2.23-rocm6.1.2 \
  -t qphu/strata-gfx906-gemini:latest \
  .
```

### 2.2 Local Native CPU Build (`-march=native`, Maximum Cold-Expert Speed on This Host Only)
```bash
DOCKER_BUILDKIT=1 docker build \
  -f tools/docker/gfx906/Dockerfile \
  --build-arg STRATA_COMMIT="$(git rev-parse HEAD)" \
  --build-arg STRATA_VERSION="v0.2.23-gfx906-gemini-native" \
  --build-arg STRATA_PORTABLE=OFF \
  -t strata-gfx906-gemini:native \
  .
```

### 2.3 Custom ROCm Base Image Build (e.g., Community Patched `mixa3607/rocm-gfx906`)
```bash
DOCKER_BUILDKIT=1 docker build \
  -f tools/docker/gfx906/Dockerfile \
  --build-arg ROCM_IMAGE="docker.io/mixa3607/rocm-gfx906:7.14-complete" \
  --build-arg STRATA_COMMIT="$(git rev-parse HEAD)" \
  --build-arg STRATA_VERSION="v0.2.23-gfx906-gemini-rocm7.14" \
  --build-arg STRATA_PORTABLE=ON \
  -t qphu/strata-gfx906-gemini:v0.2.23-rocm7.14 \
  .
```
*(When changing `ROCM_IMAGE`, start with `-e STRATA_AUTO_TUNE_ROCBLAS=1` so `tune_rocblas` calibrates for the new `rocBLAS` version.)*

### 2.4 Build Arguments Summary

| Build Arg | Default | Description |
| --- | --- | --- |
| `ROCM_IMAGE` | `docker.io/mixa3607/rocm-gfx906:7.14-complete` | Base ROCm image (official AMD ROCm 6.1.2 or community `mixa3607/rocm-gfx906:*`) |
| `STRATA_PORTABLE` | `ON` | `ON`: portable AVX2+FMA+F16C (`GGML_NATIVE=OFF`) for Docker Hub; `OFF`: `-march=native` |
| `CMAKE_HIP_FLAGS` | *(empty)* | Extra compiler flags passed to HIP compilation |
| `STRATA_COMMIT` | *(empty)* | Git revision stamped into OCI image labels |
| `STRATA_VERSION` | `v2.2.0-strata0.2.27-rocm7.14` | Version tag stamped into OCI image labels |

---

## 3. Versioning, Tags & Publishing (`qphu/strata-gfx906-gemini`)

### 3.1 Image Tagging Policy (Semantic Versioning — `MAJOR.MINOR.PATCH`)

All tags for a release point to the same OCI digest (~2.39 GB unpacked / ~481 MB compressed (2.2.0 ROCm 7.14 + Ubuntu 24.04 slim, 4 engines) on Docker Hub):

| Tag Pattern | Type | Policy & When to Bump | Example (`v0.2.23`) |
| --- | --- | --- | --- |
| `MAJOR.MINOR.PATCH` | Immutable | Pin for reproducible deployments. Bump `PATCH` for Docker/packaging or kernel fixes on the same upstream Strata version. | `1.0.1` |
| `MAJOR.MINOR.PATCH-strata<UP>-rocm<VER>` | Immutable | Full provenance combining fork SemVer, upstream Strata version, and ROCm runtime version. | `1.0.1-strata0.2.23-rocm6.1.2` |
| `MAJOR.MINOR` | Floating | Tracks the latest `PATCH` fix in the same minor series. Bump `MINOR` when rebasing to a newer upstream Strata release or adding major optimizations. | `1.0` |
| `MAJOR` | Floating | Tracks the latest compatible `1.x.x` release. Bump `MAJOR` for breaking changes (e.g., ROCm major upgrade or volume/entrypoint changes). | `1` |
| `v<UP>-rocm<VER>` | Floating | Convenience alias tracking the latest verified build for that upstream Strata + ROCm pairing. | `v0.2.23-rocm6.1.2` |
| `latest` | Floating | Always points to the newest verified stable release. | `latest` |

### 3.2 Automated Release Script (`tools/docker/gfx906/release.sh`)

Build, run all 4 MI50 GPU smoke tests (`strata-device`, `strata`, `tune_rocblas`, `strata-inkling --selfcheck`), tag all 6 SemVer aliases, and push to Docker Hub:
```bash
# Dry-run locally (build + GPU smoke-test + local tags, no push):
tools/docker/gfx906/release.sh 2.2.0 --upstream 0.2.27 --rocm 7.14 --no-push

# Official release to Docker Hub (2.2.0, 2.2, 2, 2.2.0-strata0.2.27-rocm7.14, v0.2.27-rocm7.14, latest):
tools/docker/gfx906/release.sh 2.2.0 --upstream 0.2.27 --rocm 7.14
```

### 3.3 Manual Tag & Push to Docker Hub

```bash
IMG="qphu/strata-gfx906-gemini"
docker tag "${IMG}:latest" "${IMG}:1.0.1"
docker tag "${IMG}:latest" "${IMG}:1.0"
docker tag "${IMG}:latest" "${IMG}:1"
docker tag "${IMG}:latest" "${IMG}:1.0.1-strata0.2.23-rocm6.1.2"
docker tag "${IMG}:latest" "${IMG}:v0.2.23-rocm6.1.2"

docker login -u user
for tag in 1.0.1 1.0 1 1.0.1-strata0.2.23-rocm6.1.2 v0.2.23-rocm6.1.2 latest; do
  docker push "${IMG}:${tag}"
done
```

---

## 4. Packaging Notes & Credits
- **Never `strip` HIP binaries:** Both `strata` and `strata-inkling` embed GPU kernels inside `.hip_fatbin` ELF sections; running standard `strip` can corrupt GPU code objects. Our Dockerfile preserves `.hip_fatbin` intact and runs `ldd` checks during build.
- **Container Layout Credits:** Multi-stage `/opt/strata` & `/tuning` conventions adapted from Harrison Boyd's `tools/docker/gfx906` layout (`hboyd2003`), extended to ship **both** `strata` (Qwen) and `strata-inkling` (Inkling-2-Mini), official ROCm 6.1.2 default base, portable AVX2 `ggml-cpu` build flags, `numactl`, and `STRATA_AUTO_TUNE_ROCBLAS`.

## Included Engines (`v2.2.0` · Strata `v0.2.27` · `481 MB` Compressed)

All 4 engines and diagnostic tools are bundled in `/usr/local/bin/` on slim Ubuntu 24.04 + ROCm 7.14 (`librocblas 5.5` + `HIP 7.14`):

| Binary | Target Model / Format | Key MI50 32 GB (`gfx906`) Features & Speed |
| --- | --- | --- |
| `strata` | `Qwen3.8-Flash-Next` (`IQ3_S` / `Q4_K` / `UD-Q4_K_XL`) | **100% Bitwise-Exact default:** `60.4` med (`69.0` peak) chat, `643.5` 4K, `695.3` 16K (`0.91 ms` Q6_K LM Head). Set **`STRATA_G906_FAST_RO=1`** for `71.1` peak chat (`0.50 s` TTFT), `669.6` 4K, `731.9` 16K. |
| `strata-inkling` | `Inkling-2-Mini v2` (`.strata` + `DFlash 2`) | Tiled `fdot2` FlashAttn + bundled `gfx906-inkling-hss-5.5.0.txt` (`rows=24, tuned=4`, up to `1.327x`). |
| `strata-q4-lite` | `Qwen4-35B-A3B` (`.strata` + `PLE` + `MTP` + `Loop`) | Wave64-safe + hardware `v_dot4_i32_i8` (`588` ops, `0` spill): **`56.4 tok/s`** plain (`STRATA_Q4_GRAPH=1`), **`61.5 tok/s`** MTP (`--spec 1`, `1/1 IDENTICAL`), **`34.9 tok/s`** Loop. |
| `strata-q4-gguf` | `Qwen4-35B-A3B` (GGUF / split pack) | Compiled with `-DSTRATA_GEOMETRY=q4_lite` (`STRATA_WITH_LOOP=1`, `STRATA_KV_FP8=1`). |
| `strata-topo`, `strata-device`, `tune_rocblas`, `strata-vision(-hip)` | Diagnostics, rocBLAS tuning & Vision | Full GPU/PCIe/HBM2 topology probe (`758 GB/s`), 60-CU Tensile autotuner, CPU & HIP Vision encoders. |

### Quick Run: `Qwen4-35B-A3B-Balanced.strata` (MI50 32 GB, MTP `--spec 1`)

```bash
docker run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '\%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --cap-add=SYS_NICE --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /mnt/nvme/models/q4-35b:/models:ro \
  -e STRATA_HIP_VMM=0 -e STRATA_Q4_GRAPH=1 \
  --entrypoint /usr/local/bin/strata-q4-lite \
  qphu/strata-gfx906-gemini:2.2.0 \
  --model /models/Qwen4-35B-A3B-Balanced.strata \
  --ple-gguf /models/Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP.strata --spec 1 \
  --info
```
