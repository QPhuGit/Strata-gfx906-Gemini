# Docker Guide for Strata-gfx906-Gemini (`qphu/strata-gfx906-gemini`)

> **Model Prep & Ready-to-Use Configs:** See [**`docs/USER_GUIDE_GFX906.md`**](USER_GUIDE_GFX906.md) for step-by-step setup of `Qwen4-35B-A3B GSQ-RCO IQ3_S` (`111.7 tok/s` Exact MTP, `964 / 1,266 tok/s` prefill via the bundled unified `Qwen3.8 + Qwen4` `rocBLAS 5.5` table and patched `mtp_qwen4_rt.py`), `Qwen4 .strata`, `Qwen3.8-Flash-Next`, and `Inkling-2-Mini v2`.

Official container guide for running and manually building **Strata-gfx906-Gemini `v2.6.0` (Strata `v0.2.37` / Engine `0.1.89`)** on **AMD Vega 20 (`gfx906`)** GPUs:
- **Supported GPUs:** AMD Instinct MI50 16 GB / 32 GB, Instinct MI60 32 GB, Radeon VII, Radeon Pro VII.
- **Ultra-Slim Footprint:** Slim `ubuntu:24.04` + **ROCm 7.14** (`librocblas 5.5` + `HIP 7.14`).
- **Ships All 4 Unified Engines + Diagnostics (`/usr/local/bin/`) — `0` Active VGPR Spills:**

| Binary | Target Model / Format | Key MI50 32 GB (`gfx906`) Features & Verification (`v0.2.37` / `v2.6.0`) |
| --- | --- | --- |
| `strata-nemochonk` (`0.1.89`) | `NemoChonk-Nano-95B-A7B` (`.strata v3.1` + `DMTP-5` + GPU `Vision`) | **Wave64 `gfx906` (`v2.6.0` Long-Context Overdrive):** `0` active spills, `sdot4` Trunk+2D MoE, w64 GDP, `64×64` `fdot2` Indexer, `60`-CU Radix Top-K (`64/64` bit-exact): **`981.6 tok/s`** @ 64K & **`932.3 tok/s`** @ 128K PP, **`49.57 / 48.28 tok/s`** deep decode @ 64K/128K, **`78.2 tok/s`** `DMTP-5` (`3/3` identical), `golden` 12K `100%` Top-1 / `KL 0.000013`. |
| `strata-q4` / `strata-q4-gguf` (`0.1.89`) | `Qwen4-35B-A3B` **One-Engine** (`GSQ-RCO-Q4_K_S`, `IQ3_S`, `.strata`, `UD` + `MTP` / 2-step `Loop`) | Rebased onto `v0.2.37` (`gemm.hpp` ODR & `sm_90` fixes): `IQ3_S` **`1,257 / 1,355 tok/s`** 4K/16K PP & **`102.7 / 101.8 tok/s`** MTP; `Q4_K_S` **`1,110 / 1,247 tok/s`** 4K/16K PP & **`98.97 tok/s`** MTP (`128/128` exact); `Balanced.strata` **`69.45 tok/s`** @ 16K; `Loop T=2` PASS (`rc=0`). |
| `strata` (`0.1.89`) | `Qwen3.8-Flash-Next` (`IQ3_S` / `Q4_K` / `UD-Q4_K_XL`) | `flash_next` geometry; **100% Bitwise-Exact default** (`5/5` core parity PASS, `0` spills) + opt-in **`STRATA_G906_FAST_RO=1`**. |
| `strata-inkling` (`0.1.83`) | `Inkling-2-Mini v2` (`.strata` / `IQ3_S.gguf` + `DFlash 2`) | Tiled `fdot2` FlashAttn, VRAM-aware `ink_auto_chunk`, bundled `gfx906-inkling-hss-5.5.0.txt` — `24/24` `ink_*_test` + `ink_hip_test` + `--selfcheck PASS`. |
| `strata-topo`, `strata-device`, `tune_rocblas`, `strata-vision(-hip)` | Diagnostics, rocBLAS tuning & Vision | `strata-device --list-devices` reports `arch gfx906, 32.0 GiB, wave64` (`#7627`), 60-CU Tensile autotuner, CPU & HIP Vision encoders. |

---

## 1. Quick Start — Pull from Docker Hub (`qphu/strata-gfx906-gemini`)

### Host Prerequisites
- Linux kernel with working `amdgpu`, `/dev/kfd`, and `/dev/dri` (no host ROCm userspace required — ROCm 7.14 runtime `librocblas 5.5` + `HIP 7.14` on slim Ubuntu 24.04 is bundled inside the image).
- Docker Engine (`24.0+`) with your user in the `docker` group.

### 1.1 Pull & Verify GPU Inside Container
```bash
docker pull qphu/strata-gfx906-gemini:latest

docker run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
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
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -p 127.0.0.1:8080:8080 \
  -e STRATA_HIP_VMM=0 \
  -e STRATA_ROUTE_TAIL_SKIP=0 \
  -e STRATA_MULTI_BLOCK_ARGMAX=1 \
  -e STRATA_GR_UP_OCC=1 \
  -e STRATA_MMVQ_XLDS=4 \
  -e STRATA_MMVQ_Q6X4=1 \
  -e STRATA_HIP_ADAPT_KERNEL_COPY=1 \
  -e STRATA_ADAPT_COPY_BLOCKS=16 \
  -e STRATA_ADAPT_COPY_BATCH=1 \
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
- **Strict Bitwise-Exact Mode (Default):** Leave `STRATA_G906_FAST_RO` unset (or `0`); optionally set `STRATA_HIP_PROMPT_F16=0` and `STRATA_HC_MIX_H16=0` for strict FP32 prompt parity.
- **Opt-In Max Speed Mode (Wave 3 Rounding-Only):** Add `-e STRATA_G906_FAST_RO=1` to enable `steddyman` (`DENSE=15`/`DOWN=1`), `MMVQ_IACC=7`/`IACC_XLDS=7`, and `STRATA_PROMPT_ATTN_GFX906=1` (`71.1` peak chat / `669.6` 4K / `731.9 tok/s` 16K). See [`docs/GFX906_OPTIMIZATION.md`](GFX906_OPTIMIZATION.md) for the full `STRATA_*` environment variable table.

### 1.4 First-Boot `rocBLAS` Auto-Tuning (`STRATA_AUTO_TUNE_ROCBLAS`)
`rocBLAS` tuning measures pure GPU HBM2 GEMMs via `hipEventElapsedTime` (unaffected by host CPU or RAM speed), **but optimal kernels depend on GPU CU count (`60` CU MI50/Radeon VII vs `64` CU MI60), TDP/clocks (`150W` vs `300W`), `sramecc`, and exact `rocBLAS` version**:
- `STRATA_AUTO_TUNE_ROCBLAS=defaults` *(default)*: Instant start — if `STRATA_HIP_PROMPT_F16=1` and `/tuning` is empty on ROCm 7.14 (`rocBLAS 5.5.0.cd957402309`), seeds `/tuning` with the bundled 85-solution 60-CU reference table in `0 s`.
- `STRATA_AUTO_TUNE_ROCBLAS=1` *(recommended for 64-CU MI60, 225W–300W cards, or custom `ROCM_IMAGE`)*: Automatically runs `tune_rocblas` **once** on first boot and caches the result in `/tuning`.
- `STRATA_AUTO_TUNE_ROCBLAS=0`: Disable auto-seeding / auto-tuning (use default rocBLAS kernels).

### 1.5 Run Inkling-2-Mini (`strata-inkling`) Directly
```bash
docker run --rm $NUMA_FLAGS \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -e STRATA_ROCBLAS_TUNING=/opt/strata/tuning-defaults/gfx906-inkling-hss-5.5.0.txt \
  -v /mnt/nvme/models/inkling2mini:/models:ro \
  --entrypoint /usr/local/bin/strata-inkling \
  qphu/strata-gfx906-gemini:latest \
  --bench --draft off --native /models/strata/Inkling-2-Mini-SQ-20.strata --prompt-len 4096 --gen 32
```

### 1.6 Run Qwen4-35B-A3B One-Engine (`strata-q4` / `strata-q4-gguf 0.1.85`)
Starting with upstream `v0.2.34+` (`v2.4.0`), standalone `strata-q4-lite` is retired: **`/usr/local/bin/strata-q4`** (symlinked to `/usr/local/bin/strata-q4-gguf`) runs **`GSQ-RCO`**, **`UD`**, and **`.strata`** tiers (after one-time local dense conversion via `strata models move-to-main` or `terminal/tools/qwen4_strata_to_gguf.py` + `iq_pack.py --compat-bf16` + `qwen4_strata_pack_fix.py --q4s`; see [`docs/USER_GUIDE_GFX906.md`](USER_GUIDE_GFX906.md)):
```bash
docker run --rm $NUMA_FLAGS \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --cap-add=SYS_NICE --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /mnt/nvme/models/q4-35b:/models:ro \
  -e HSA_ENABLE_SDMA=0 \
  -e STRATA_HIP_VMM=0 \
  -e STRATA_ATTN_LANECELL=0 \
  --entrypoint /usr/local/bin/strata-q4 \
  qphu/strata-gfx906-gemini:latest \
  --version
```
*(Serve `GSQ-RCO`, `UD`, or converted `.strata` tiers via `--config /config/active.json` pointing `"exe"` to `/usr/local/bin/strata-q4` or `/usr/local/bin/strata-q4-gguf`.)*

### 1.7 Run NemoChonk-Nano-95B-A7B (`strata-nemochonk 0.1.89` + `DMTP-5` + GPU `Vision`)
On MI50 32 GB + 64–96 GB RAM, `NemoChonk-Nano-95B-A7B-Ultra.strata` (`47.22 GiB`) holds ~59% hot experts in VRAM and ~41% in pinned RAM (`0` SSD reads), reaching **`78.2 tok/s`** with `DMTP-5` (`3/3` identical), **`981.6 / 932.3 tok/s`** 64K/128K prefill, and **`49.57 / 48.28 tok/s`** deep decode at 64K/128K:
```bash
docker run --rm $NUMA_FLAGS \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --cap-add=SYS_NICE --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /mnt/nvme/models/Nemochonk-nano:/models:ro \
  -e HSA_ENABLE_SDMA=0 \
  --entrypoint /usr/local/bin/strata-nemochonk \
  qphu/strata-gfx906-gemini:latest \
  --info /models/NemoChonk-Nano-95B-A7B-Ultra.strata
```

---

## 2. Manual Docker Build Guide

Clone the repository and run `docker build` from the **repository root** (BuildKit automatically reads `tools/docker/gfx906/Dockerfile.dockerignore`):
```bash
git clone https://github.com/QPhuGit/Strata-gfx906-Gemini.git
cd Strata-gfx906-Gemini
```

### 2.1 Portable AVX2 Build (Recommended for Docker Hub / Multi-Machine Sharing)
Uses `STRATA_PORTABLE=ON` (`-DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON`) on Stage 1 `docker.io/mixa3607/rocm-gfx906:7.14-complete` (TheRock ROCm 7.14 + Clang 23) and Stage 2 slim `ubuntu:24.04`, ensuring zero `SIGILL` across all x86-64 AVX2 CPUs:
```bash
DOCKER_BUILDKIT=1 docker build \
  -f tools/docker/gfx906/Dockerfile \
  --build-arg STRATA_COMMIT="$(git rev-parse HEAD)" \
  --build-arg STRATA_VERSION="v2.6.0" \
  --build-arg STRATA_PORTABLE=ON \
  -t qphu/strata-gfx906-gemini:2.6.0 \
  -t qphu/strata-gfx906-gemini:latest \
  .
```

### 2.2 Local Native CPU Build (`-march=native`, Maximum Cold-Expert Speed on This Host Only)
```bash
DOCKER_BUILDKIT=1 docker build \
  -f tools/docker/gfx906/Dockerfile \
  --build-arg STRATA_COMMIT="$(git rev-parse HEAD)" \
  --build-arg STRATA_VERSION="v2.6.0-native" \
  --build-arg STRATA_PORTABLE=OFF \
  -t strata-gfx906-gemini:native \
  .
```

### 2.3 Custom ROCm Base Image Build (e.g., Newer `mixa3607/rocm-gfx906:*` Tag)
```bash
DOCKER_BUILDKIT=1 docker build \
  -f tools/docker/gfx906/Dockerfile \
  --build-arg ROCM_IMAGE="docker.io/mixa3607/rocm-gfx906:7.14-complete" \
  --build-arg STRATA_COMMIT="$(git rev-parse HEAD)" \
  --build-arg STRATA_VERSION="v2.6.0" \
  --build-arg STRATA_PORTABLE=ON \
  -t qphu/strata-gfx906-gemini:2.6.0 \
  .
```
*(When changing `ROCM_IMAGE` to a different `rocBLAS` version, start with `-e STRATA_AUTO_TUNE_ROCBLAS=1` so `tune_rocblas` calibrates for the new library.)*

### 2.4 Build Arguments Summary

| Build Arg | Default | Description |
| --- | --- | --- |
| `ROCM_IMAGE` | `docker.io/mixa3607/rocm-gfx906:7.14-complete` | Stage 1 ROCm build image (`mixa3607/rocm-gfx906:7.14-complete` TheRock + Clang 23) |
| `STRATA_PORTABLE` | `ON` | `ON`: portable AVX2+FMA+F16C (`GGML_NATIVE=OFF`) for Docker Hub; `OFF`: `-march=native` |
| `CMAKE_HIP_FLAGS` | *(empty)* | Extra compiler flags passed to HIP compilation |
| `STRATA_COMMIT` | *(empty)* | Git revision stamped into OCI image labels |
| `STRATA_VERSION` | `v2.6.0` | Version tag stamped into OCI image labels |

---

## 3. Versioning, Tags & Publishing (`qphu/strata-gfx906-gemini`)

### 3.1 Image Tagging Policy (Semantic Versioning — `MAJOR.MINOR.PATCH`)

All tags for a release point to the same OCI digest (`~2.39 GB` unpacked / `~481 MB` compressed on Docker Hub):

| Tag Pattern | Type | Policy & When to Bump | Example (`v2.6.0` / `v0.2.37`) |
| --- | --- | --- | --- |
| `MAJOR.MINOR.PATCH` | Immutable | Pin for reproducible deployments. Bump `PATCH` for Docker/packaging or kernel fixes on the same upstream Strata version. | `2.6.0` |
| `MAJOR.MINOR` | Floating | Tracks the latest `PATCH` fix in the same minor series. Bump `MINOR` when rebasing to a newer upstream Strata release or adding major optimizations/engines. | `2.6` |
| `MAJOR` | Floating | Tracks the latest compatible `2.x.x` release. Bump `MAJOR` for breaking changes (e.g., ROCm major upgrade or volume/entrypoint changes). | `2` |
| `latest` | Floating | Always points to the newest verified stable release. | `latest` |

### 3.2 Automated Release Script (`tools/docker/gfx906/release.sh`)

Build, run all 6 MI50 GPU smoke tests (`strata-device`, `strata`, `tune_rocblas`, `strata-inkling --selfcheck`, `strata-q4` One-Engine / `strata-vision` / `strata-topo`, and `strata-nemochonk 0.1.89`), tag all 4 SemVer aliases, and push to Docker Hub:
```bash
# Dry-run locally (build + 6 GPU smoke-tests + local tags, no push):
tools/docker/gfx906/release.sh 2.6.0 --no-push

# Official release to Docker Hub (2.6.0, 2.6, 2, latest):
tools/docker/gfx906/release.sh 2.6.0
```

### 3.3 Manual Tag & Push to Docker Hub

```bash
IMG="qphu/strata-gfx906-gemini"
docker tag "${IMG}:latest" "${IMG}:2.6.0"
docker tag "${IMG}:latest" "${IMG}:2.6"
docker tag "${IMG}:latest" "${IMG}:2"

docker login
for tag in 2.6.0 2.6 2 latest; do
  docker push "${IMG}:${tag}"
done
```

---

## 4. Packaging Notes & Credits
- **Never `strip` HIP binaries:** All HIP engines (`strata-nemochonk`, `strata`, `strata-q4` / `strata-q4-gguf`, `strata-inkling`, `strata-vision-hip`) embed GPU kernels inside `.hip_fatbin` ELF sections; running standard `strip` corrupts GPU code objects. Our Dockerfile preserves `.hip_fatbin` intact, stamps `/usr/local/bin/BUILD.json` with `"version":"0.1.89"`, `"nemochonk":true` + `"features":["strata_on_main","strata_vision"]`, and validates shared-library closure via `ldd` during build.
- **Slim Runtime Filtering:** Stage 1 builds on `mixa3607/rocm-gfx906:7.14-complete` (TheRock ROCm 7.14 + Clang 23), then Stage 2 copies only the `ldd`-resolved ROCm `.so` libraries and `gfx906` Tensile catalog onto `ubuntu:24.04`.
- **Container Layout Credits:** Multi-stage `/opt/strata` & `/tuning` conventions adapted from Harrison Boyd's `tools/docker/gfx906` layout (`hboyd2003`), combined with `mixa3607/ML-gfx906` ROCm 7.14 runtime, and extended to ship the unified One-Engine stack (`strata`, `strata-q4` / `strata-q4-gguf`, `strata-inkling`, `strata-vision`, `strata-vision-hip`), `strata-topo`, portable AVX2 build flags, `numactl`, `STRATA_AUTO_TUNE_ROCBLAS`, and bundled `rocBLAS 5.5` tuning tables.
