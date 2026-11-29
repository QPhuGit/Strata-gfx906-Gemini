# General AMD HIP & Vega 20 (`gfx906`) Optimizations for Strata v0.2.23

Unified optimization branch (`gfx906-opt-0.2.23`) for **`strata 0.1.70`** (Qwen3.8-Flash-Next / Qwen3.6-35B-A3B) and **`strata-inkling 0.1.70`** (Inkling-2-Mini + DFlash 2) built on upstream **`Strata v0.2.23`**.

> *Optimization engineering & ISA analysis developed with **Gemini Argon and Neon**.*

## Design Policy
1. **100% Bitwise Parity / 0% Quality Degradation:** No lossy approximations (Fast mode, FP8 trunk, and `--turbo` tail-skip remain disabled). Every optimization is gated by bit-exact parity tests (`22/22` CTest, `ink_hip_test`, `--selfcheck --verify-hash`, and `--spec-check` with `max|dlogit| = 0`).
2. **General Multi-GPU Solution & Automatic Rollback (Zero 16 GB / MI50 Hardcoding):**
   - Works across MI50 16 GB / 32 GB, MI60 32 GB, Radeon Pro VII, RDNA2/3/4, CDNA, and NVIDIA CUDA without touching CUDA or RDNA3/4 default paths.
   - Device ISA optimizations (`ds_swizzle_b32`, GFX9 DPP, SGPR `v_perm_b32`, `__launch_bounds__`) are strictly scoped with `#if defined(__gfx906__)`.
   - Runtime dispatch checks `is_amd_gfx9_arch(arch_name)` (leaving unrecognized GPUs on upstream defaults), dynamically loads `librocblas.so.4` via `dlopen` with automatic fallback, sizes `tight_chunk` dynamically against actual staging buffer bytes, pins hybrid RAM arenas via `hipHostRegisterPortable` with graceful unpinned fallback, and respects Linux NUMA `sched_getaffinity`.

## Build Instructions (`gfx906`, ROCm 6.1+)
```bash
cmake -S engine -B build-gfx906-0.2.23 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON \
  -DSTRATA_ENABLE_HIP=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_HIP_ARCHS=gfx906 \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DSTRATA_BUILD_INKLING=ON \
  -DSTRATA_BUILD_INKLING2=ON \
  -DSTRATA_BUILD_TESTS=ON

ninja -C build-gfx906-0.2.23 -j8 strata strata-device strata-inkling ink_hip_test ink_hip_gguf_types_test ink_host_sk_test
```

## Parity Verification (`100% PASS`)

- **CTest Parity Suite:** `22/22 passed` (`20/20` Qwen GPU + AVX2 parity tests, `ink_host_sk_test`, and `ink_hip_gguf_types_test` verifying all 6 GSQ-RCO `IQ3_S` types + 10 GGUF control types).
- **`ink_hip_test`:** `OVERALL: PASS` (`SF4 M=1`: `13.6 us`, `SF4 M=8`: `50.6 us` with `rel_l2 = 8.14e-8`).
- **`--selfcheck --verify-hash`:** `PASS` across `GSQ-RCO IQ3_S.gguf` (`3072/3072` native lossless, `hybrid=0`, `FP16 KV`), `SQ-15.strata`, and `SQ-20.strata`.
- **`--spec-check` (`DFlash 2` on Wave64):** `RESULT: identical`, `max|dlogit| = 0` across windows `M = 2, 3, 4, 8` and `taps 0..3`; `100%` exact token-ID match over 600 real generated tokens (`SQ-15` &amp; `IQ3_S`).

## Inkling-2-Mini Benchmarks (Radeon Pro VII `gfx906` 150W + Dual Xeon E5-2673 v4 Node 1, 18 Threads)

| Model (`prompt=1024, gen=128`, `FP16 KV`)          | Baseline `0.1.66` (`FP8 KV`)          | Final `0.1.70` (`FP16 KV`, `--draft off`)                                       | Real-Text Decode (`--draft off` / **`DFlash 2`** ) |
|----------------------------------------------------|---------------------------------------|---------------------------------------------------------------------------------|----------------------------------------------------|
| **`GSQ-RCO IQ3_S.gguf`** (`11.43 GB`, `100% VRAM`) | `64.4 ppts` / `29.6 tps` (`hybrid=1`) | **`359.4 ppts` (`5.58x`)** / **`37.8 tps`**                                     | **`41.3 tok/s`** / **`43.5 tok/s` (`45.4` peak)**  |
| **`SQ-15.strata`** (`14.35 GB`, `100% VRAM`)       | `81.1 ppts` / `27.4 tps`              | **`346.0–358.4 ppts` (`4.42x`)** / **`40.6–40.9 tps`**                          | **`44.9 tok/s`** / **`46.6 tok/s` (`46.9` peak)**  |
| **`SQ-20.strata`** (`19.37 GB`, Hybrid Pinned RAM) | `126.8 ppts` / `5.3 tps`              | **`368.2 ppts` (`2.90x`)** / **`14.4–14.6 tps`** (`16.8 tps` @ `11.8 GiB` VRAM) | —                                                  |

### Recommended Runtime Flags

- **`GSQ-RCO IQ3_S.gguf` + `DFlash 2` (`100% VRAM`, `FP16 KV`):** Place `dflash2.safetensors` alongside the `.gguf` and run normally (`--cpu-threads 18`).
- **`SQ-15.strata` + `DFlash 2` on 16 GB card (`100% VRAM`, `FP16 KV`, `~1.8 GiB` free):** `--vram-experts-gb 11.5 --draft on` (on 32 GB MI50/MI60, auto-loads with no extra flags).
- **`SQ-20.strata` Hybrid on 16 GB card:** Pass `--draft off` (keeps `414 MiB` VRAM for experts instead of an unused hybrid drafter; optionally `--vram-experts-gb 11.8` for `16.8 tps` decode).

