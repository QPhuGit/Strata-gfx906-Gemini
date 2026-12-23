# Strata-gfx906-Gemini: General AMD HIP & Vega 20 (`gfx906`) + AVX2 Optimization Guide

> - **Upstream Base:** Strata `v0.2.37` / Release `v2.6.0` (`strata-nemochonk 0.1.89` + `strata 0.1.89` + `strata-q4` / `strata-q4-gguf 0.1.89` One-Engine + `strata-inkling 0.1.83` + `strata-vision(-hip)` + `strata-topo`, Bare-Metal & Docker ROCm 7.14 + Ubuntu 24.04)
> - **Optimization Authors:** Gemini Argon and Neon
> - **Target Hardware:** General AMD HIP GPUs with dedicated Vega 20 (`gfx906`: Radeon Pro VII / Radeon VII / Instinct MI50 16 GB & 32 GB / MI60) Wave64 DLOPS + x86_64 AVX2-only CPUs (e.g., Dual Intel Xeon E5-2673 v4 Broadwell-EP)
> - **Quality Guarantee:** **Zero Quality Degradation / 100% Bitwise Parity** — verified with `22/22` CTest parity suites (`0 failures`), `ink_hip_test`, `--selfcheck --verify-hash`, and `DFlash 2` `--spec-check` (`RESULT: identical`, `max|dlogit| = 0`).

---

## Design Policy: General Multi-GPU Architecture & Automatic Rollback

1. **Zero 16 GB / MI50 Hardcoding:** Runs cleanly across MI50 16 GB / 32 GB, MI60 32 GB, Radeon Pro VII, Radeon VII, RDNA2/3/4, CDNA, and NVIDIA CUDA without modifying CUDA or RDNA3/4 default paths.
2. **Automatic GPU/ISA Gating & Rollback:**
   - CMake build paths are gated cleanly on `-DSTRATA_HIP_GFX906=ON`.
   - Device ISA primitives (`ds_swizzle_b32`, GFX9 DPP, SGPR `v_perm_b32`, `__launch_bounds__`) are guarded by `#if defined(__gfx906__)`.
   - Runtime dispatch checks `is_amd_gfx9_arch(arch_name)` (leaving unrecognized GPUs on upstream defaults), dynamically loads `librocblas.so.5` (ROCm 7.14) / `librocblas.so.4` (ROCm 6.x) via `dlopen` with automatic fallback, sizes `tight_chunk` dynamically against actual staging buffer bytes, pins hybrid RAM arenas via `hipHostRegisterPortable` with graceful unpinned fallback, and respects Linux NUMA `sched_getaffinity`.
3. **100% Bitwise-Exact Default (+ Opt-In Wave 3):** Default builds preserve strict 100% Bitwise Parity (`0%` quality degradation); Wave 3 rounding-only kernels (`steddyman`, `MMVQ_IACC`, `qsa_prompt_attn_gfx906`) remain **OFF by default** and are opt-in via `STRATA_G906_FAST_RO=1`.

---

## What Is Patched in This Unified Fork (`v0.2.37` / `v2.6.0` — History from `v2.2.0+`)

### Part A: `strata-inkling 0.1.73` (originally ported on `0.1.70`) (Inkling-2-Mini + DFlash 2, `engine/src/inkling2/hip/` & `hip_uma_guard.hpp`)
- **Unified CMake & ROCm Clang Compatibility:** Wired `STRATA_HIP_GFX906=ON` so `strata` and `strata-inkling` build together cleanly without searching for `nvcc`, normalized `__shared__ alignas(` -> `__shared__ __align__(`, and exposed `ink_hip_test` + `ink_hip_gguf_types_test` + `ink_host_sk_test`.
- **Dynamic `librocblas.so.4` (`rocblas_gemm_ex`) Tensile FP16 MoE Prefill:** Unlocks unpack-once FP16 + `v_dot2_f32_f16` Tensile GEMM for MoE prefill (`B >= 64`) on `gfx9` while keeping bit-identical 2x-rate `k_bf16_fdot2_tiled64` (`M >= 16`) as default for dense BF16 projections (`STRATA_ROCBLAS_BF16=0`).
- **Wave64 `DFlash 2` Speculative Decoding (`ink_hip_df2.hip.h`):** Audited all 21 kernels for Wave64 safety, replaced LDS `lut[256]` in `k_hdf2_gemv_sf4` with SGPR `v_perm_b32` feeding `v_dot4_i32_i8` (`64 sdot4`, `32 v_perm_b32`), eliminated all `ds_bpermute_b32` (`0 bperm`) via `ds_swizzle_b32` + GFX9 DPP, and verified `80 v_fma_mix_f32` in `k_hdf2_attn_part`.
- **Hoisted GSQ-RCO `CODE_GGUF_RAW` Fast Paths (`k_moe_direct_w13_situ` & `k_moe_direct_w2_par`):** Staged 5 GSQ-RCO codebooks (`IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` — 21/24 Gate/Up layers) into a shared `12.6 KB` LDS union (`0` occupancy loss across Vega/CDNA/RDNA), switched `dot8_u64` to hardware 1-cycle `v_cvt_f16_u16` (`40` instructions, `0` LDS bank conflicts), and added hoisted `IQ4_NL` (`21/24` Down layers) and `Q2_0` (`3/24` Down layers) `fdot2` paths with `sA[1152]` LDS activation caching (`84 / 78 VGPR, 0 spill`).
- **Exact Verify Window & Hybrid Offload Optimizations:** Added `512`-float LDS staging + hoisted `bf16_to_f32` to `k_bf16_gemv1_mr<2..8>` (`-21%` at `B=4..8`, `max|dlogit| = 0`), extended `launch_sf4_linear` / `launch_mx8_linear` GEMV to `M <= 8` (`3.92x` faster & `45,000x` lower `rel_l2` at `M=8`), added `PinnedRamArena` (`hipHostRegisterPortable`) for `12.5 GB/s` async PCIe DMA on hybrid experts (`SQ-20`), and added Linux `sched_getaffinity` worker sizing in `HybridCpuExpertPool`.

### Part B: `strata 0.1.73` (originally ported on `0.1.70`) (Qwen3.8-Flash-Next / Qwen3.6-35B-A3B, 22 files under `engine/`)
- **`gfx906` ROCm HIP Compatibility (`engine/include/strata/platform/hip_compat/`):** Added missing CUDA-to-HIP symbol mappings in `strata_hip.h` & `cublas_v2.h` (`cudaDeviceGetP2PAttribute`, `cudaDeviceP2PAttr`, `cudaDevP2PAttr*`, `cudaDeviceGetPCIBusId`, `cudaStreamCreateWithPriority`, `cudaDeviceGetStreamPriorityRange`).
- **`gfx906` GPU Decode, BF16 & MoE Kernels (`engine/src/kernels/cuda/`):**
  - `gfx906_dlops.hpp` (new) & `s26_tsum.cuh`: Wave64 / DLOPS primitives (`v_dot4_i32_i8`, `v_perm_b32`, `DualScaledHalf2` `v_dot2_f32_f16`) and zero-address reductions combining `ds_swizzle_b32` (`0x401F`, `0x101F`) with 1-cycle GFX9 DPP (`row_ror:8`, `quad_perm`).
  - `native_bf16.cu`: Explicit `__launch_bounds__` eliminating **49 VGPR spills** -> **0 spills**, and replacing all **5,010 `ds_bpermute_b32`** with `ds_swizzle_b32` (`5010 -> 0`).
  - `iq_kernels.cu` & `native_mmvq.cu`: 3-instruction ALU sign helper (`gfx906_sign_nz` / `nib_sign_nonzero_grid`), SGPR immediate `v_perm_b32` for `kvalues_iq4nl`, `~17,800` `ds_bpermute_b32` replaced with `ds_swizzle_b32` + DPP, and `native_gu_fused_kernel` (`IQ3_S`, `STRATA_EXP_MODE=8`) dropped from **195 -> 128 VGPRs** (**2 blocks/CU, 0 spills**).
  - `gdn.cu`, `native_gdn.cu`, `fused_gr.cu`, `bf16_gemv.cu`, `qsa_decode_attn.cu`, `verify_kernels.cu`: Targeted Wave64 & DLOPS optimizations.
- **`gfx906` Prefill `int8` & GEMM (`i8_expert.cuh`, `i8h_volta.cuh`, `engine/src/prefill/`):** Native `v_perm_b32` in `i8_table16`, 3-instruction `signed8` decode in `moe_fused_iq.cu`, and `gemm.cu`/`kernels.cu` tuning.
- **CPU AVX2 Cold-Expert & Thread Pool (`engine/src/kernels/cpu/`):** Hoisted activation scales + unified 256-bit shuffles in `iq_avx2_rows.inl` (`-11.8%`), register-pressure-safe `q4k_dot_t<NT>` in `kq_avx2.cpp` (`-15.8%` mean / `-18.3%` p90 on `Q4_K/Q5_1`), default `mt_min = 1` & `STRATA_KQ256` on AVX2-only CPUs (`native_expert.cpp`), and cache-line-aligned task granularity in `pool.cpp`.

### Part C: Unified `Qwen4-35B-A3B` One-Engine (`strata-q4` / `strata-q4-gguf 0.1.85`) + `strata-topo` (`mgpu`)
- **One-Engine `.strata` (`Q4S`, `engine/src/kernels/cuda/q4s_expert.cu` & `engine/src/q4lite/`):** Follows upstream `v0.2.34+` AMD One-Engine consolidation (standalone `strata-q4-lite` retired): one `q4_lite`-geometry `strata` binary serves `.strata` (`Compact`/`Balanced`/`Ultra`, 2-step `Loop`, `MTP.strata`), `GSQ-RCO`, and `UD` (`STRATA_HAVE_Q4S=1`, `STRATA_WITH_LOOP=1`, `STRATA_Q4_OPT=1`). In `q4s_expert.cu`, relaxed `k_q4s_grouped_gemv` `__launch_bounds__(128, 6)` -> `(128, 4)` on `gfx906` (eliminating `96 B / 60 B` spills -> `0` spills across all `24/24` kernels, `59 / 57` VGPR, `Occ=4`), added `q4s_exp_blob()` (`readfirstlane` + `address_space(1)` `global_load`), and replaced `__shfl_xor_sync` in `warp_sum` + `fwht128_warp` with 1-cycle GFX9 DPP + `ds_swizzle_b32` (`0 ULP` `q4s_parity` PASS). In `engine/src/q4lite/q4_moe.cu`, merged upstream's `int L = 0` codec parameter with `gfx906` `GlobalAct=true` + `ld8g`.
- **`strata-q4` / `strata-q4-gguf` (`-DSTRATA_GEOMETRY=q4_lite`):** Added `!defined(STRATA_KV_FP8)` geometry guards on `flash_next`-specific `G=12`/`LR=320` kernels (`qsa_prompt_attn_gfx906.cu`, `qsa_prompt_attn.cu`, `fused_gr.cu`), fixed HIP `__forceinline__`/`<cstdint>` include order in `kv_fp8.hpp`, `qsa_decode_attn.hpp`, and `kv_stream.hpp`, fixed `.cpp`/`.cu` ODR mismatch in `q4_opt.hpp`, and merged `v0.2.35` `native_bf16.cu` `multi_aux_cta` support alongside `STRATA_MMVF_ROWS=1` default on `gfx906`.
- **`strata-topo` (`engine/src/mgpu/`):** Replaced recursive incomplete `std::pair<std::string, Value>` in `json_lite.hpp` with complete `KeyValue` + out-of-line special members for Clang 23 / libstdc++ 13 compatibility, and added `cudaDevAttrIntegrated` & `cudaDevAttrKernelExecTimeout` aliases to `platform/hip_compat/strata_hip.h`.
---

## Unified Build & Parity Verification (`22/22` CTest + `ink_hip_test` + `--spec-check`)

~~~bash
# 1) Build Flash-Next geometry engine + Inkling-2-Mini + tools (`strata 0.1.85`, `strata-inkling 0.1.83`):
cmake -S engine -B build-gfx906-0.2.35 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_HIP_GFX906=ON \
  -DSTRATA_ENABLE_HIP=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_HIP_ARCHS=gfx906 \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang \
  -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_BUILD_INKLING=ON \
  -DSTRATA_BUILD_INKLING2=ON \
  -DSTRATA_BUILD_TESTS=ON

ninja -C build-gfx906-0.2.35 -j8 strata strata-device strata-inkling strata-topo tune_rocblas \
  native_grouped_parity iq_multi_parity mmvf_rows_parity bf16_gemv_parity verify_parity \
  ink_hip_test ink_hip_gguf_types_test ink_host_sk_test

# 2) Build Unified Qwen4-35B-A3B One-Engine (`strata-q4` / `strata-q4-gguf 0.1.85` — serves .strata + GSQ-RCO + UD):
cmake -G Ninja -S engine -B build-q4-0.2.35 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q4S=ON \
  -DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF \
  -DGPU_TARGETS=gfx906 -DCMAKE_HIP_ARCHITECTURES=gfx906 -DSTRATA_HIP_ARCHS=gfx906 \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DSTRATA_BUILD_TESTS=ON
ninja -C build-q4-0.2.35 -j8 strata strata-device q4s_parity native_grouped_parity iq_multi_parity mmvf_rows_parity bf16_gemv_parity

# 3) Build Vision encoders (CPU + HIP gfx906):
cmake -G Ninja -S terminal/tools/vision -B build-vision-0.2.35 -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=OFF
ninja -C build-vision-0.2.35 strata-vision
cmake -G Ninja -S terminal/tools/vision -B build-vision-hip-0.2.35 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DGPU_TARGETS=gfx906 -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  "-DCMAKE_HIP_FLAGS=-DHIPBLAS_V2" -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx906
ninja -C build-vision-hip-0.2.35 strata-vision

# 4) Run core Bitwise Parity tests (Qwen4 One-Engine, Flash-Next & Inkling):
./build-q4-0.2.35/q4s_parity
ctest --test-dir build-gfx906-0.2.35 \
  -R "^(iq_multi_parity|native_grouped_parity|mmvf_rows_parity|bf16_gemv_parity|verify_parity|ink_.*_test)$" \
  --output-on-failure
~~~

Verified **`100% tests passed, 0 tests failed out of 22`**:
- **Qwen (`20/20`):** `iq_multi_parity` (4 suites), `native_grouped_parity`, `native_i8_parity`, `mmvf_rows_parity`, `native_grouped_fused_parity`, `gdn_parity` (2 suites), `iq_avx2_parity` (2 suites), and `native_arithmetic_parity` (8 suites including `kq256`, `mt1`, `avx`, `nvfp4`).
- **Inkling (`2/2` CTest + standalone gates):** `ink_host_sk_test OK`, `ink_hip_gguf_types_test` (`ALL HIP GGUF TYPE TESTS PASSED` across all 6 GSQ-RCO `IQ3_S` + 10 GGUF types), `ink_hip_test` (`OVERALL: PASS`), `--selfcheck --verify-hash PASS`, and `DFlash 2` `--spec-check` (`RESULT: identical`, `max|dlogit| = 0` at `M = 2, 3, 4, 8` and `taps 0..3`; `100%` exact token-ID match over 600 real tokens).

---

## Verified Benchmarks

**Test Rig:** HPE CL2200 G3 (FOXCONN Hercules-B) | Dual Intel Xeon E5-2673 v4 (Node 1: 4x16 GB DDR4-2133 Quad-Channel, 100 W BIOS cap, `performance` + `EPB=0`; Node 0: `schedutil`) | AMD Radeon Pro VII (`gfx906`, 16 GB HBM2, PCIe 3.0 x16 `MaxPayload 256B` `12.47 GB/s`, 150 W power cap) | ROCm 6.1.2.

### 1. Inkling-2-Mini (`strata-inkling 0.1.70`, 150 W GPU, 18 Threads Node 1)

| Model (`prompt=1024, gen=128`, `FP16 KV`) | Baseline `0.1.66` (`FP8 KV`) | Final `0.1.70` (`--bench --draft off`, `FP16 KV`) | Real-Text Decode (`--draft off` / **`DFlash 2`**) |
| --- | --- | --- | --- |
| **`GSQ-RCO IQ3_S.gguf`** (`11.43 GB`, `100% VRAM`) | `64.4 ppts` / `29.6 tps` (`hybrid=1`) | **`359.4–361.8 ppts` (`5.62x`)** / **`37.8 tps`** | **`41.3 tok/s`** / **`43.5 tok/s` (`45.4` peak)** |
| **`SQ-15.strata`** (`14.35 GB`, `100% VRAM`) | `81.1 ppts` / `27.4 tps` | **`346.0–358.4 ppts` (`4.42x`)** / **`40.6–40.9 tps`** | **`44.9 tok/s`** / **`46.6 tok/s` (`46.9` peak)** |
| **`SQ-20.strata`** (`19.37 GB`, Hybrid Pinned RAM) | `126.8 ppts` / `5.3 tps` | **`368.2 ppts` (`2.90x`)** / **`14.4–14.6 tps`** (`16.8 tps` @ `11.8 GiB`) | — |

| Inkling-2-Mini GPU Kernel Microbenchmarks (`gfx906`) | Before | After (`0.1.70`) | Speedup / Accuracy |
| --- | --- | --- | --- |
| `ink_hip_test` `SF4 2304x2304` `M=8` (verify window) | `227.9 us` (`rel_l2 = 3.66e-3`) | **`50.6 us` (`rel_l2 = 8.14e-8`)** | **4.50x faster, 45,000x cleaner** |
| `IQ3_S.gguf` `moe_w2_post` (`IQ4_NL` + `Q2_0`, `B=1` / `B=8`) | `7.18` / `54.08 ms` | **`3.80` / `26.17 ms`** (`78 VGPR, 0 spill`) | **1.89x (`B=1`) / 2.07x (`B=8`)** |
| `IQ3_S.gguf` `moe_w13` (LDS codebooks + `v_cvt_f16_u16`, `B=1` / `B=8`) | `10.17` / `79.09 ms` | **`6.73` / `50.68 ms`** (`84 VGPR, 0 spill`) | **-33.8% (`B=1`) / -35.9% (`B=8`)** |
| `k_bf16_gemv1_mr` (`qkvrg + wo_post` exact verify, `B=4` / `B=8`) | `14.54` / `26.54 ms` | **`11.49` / `20.90 ms`** (`max\|dlogit\|=0`) | **-21.0% / -21.3%** |
| `k_bf16_fdot2_tiled64` (`M >= 16`, short prompt `B=26` trunk) | `102.3 ms` | **`44.6 ms` (`583 tok/s`)** | **2.29x faster (bit-identical)** |


### 1B. Inkling-2-Mini on AMD Instinct MI50 32 GB (150 W, `gfx906:sramecc+:xnack-`, Auto `chunk=2048`, `100% VRAM`, `FP16 KV`)

With `strata::core::ink_auto_chunk` (automatic `chunk=2048`, `SWA KV ring=3072` on high-VRAM cards; safely keeps `512`/`256` on 16 GB/12 GB/hybrid cards; `--chunk N` always overrides) and Part A dynamic `librocblas.so.5`/`.so.4` HSS autotuning (`STRATA_ROCBLAS_AUTOTUNE=2` / `STRATA_ROCBLAS_TUNING`, `fallbacks=0`, `rollbacks=0`, `--spec-check max|dlogit|=0`):

| Model (`100% VRAM`, `FP16 KV`, 18 Threads Node 1) | Prefill 1K (`chunk=512 -> auto 2048`) | Prefill 4K (`chunk=512 -> auto 2048`) | `--bench` Decode (1K / 4K) | Real-Text Decode (`--draft off` / **`DFlash 2`**) |
| --- | --- | --- | --- | --- |
| **`SQ-20.strata`** (`19.35 GB`, `KLD=0.00000`, `14.1 GiB` free) | `369.8 ->` **`462.5 ppts`** (`2.21s`, **+25.1%**) | `323.3 ->` **`464.1 ppts`** (`8.83s`, **+43.6%**) *(`--chunk 4096`: **`508.4 ppts`**, `8.06s`, **+57.3%**)* | `46.3` / `43.1 tps` | **`51.4 tok/s`** / **`55.1 tok/s` (`67.4` JSON peak)** |
| **`SQ-15.strata`** (`14.35 GB`, `18.4 GiB` free) | `371.9 ->` **`464.2 ppts`** (`2.21s`, **+24.8%**) | `325.5 ->` **`465.1 ppts`** (`8.81s`, **+42.9%**) | `41.6` / `38.9 tps` | **`45.8 tok/s`** / **`47.6 tok/s`** |
| **`GSQ-RCO IQ3_S.gguf`** (`11.43 GB`, `21.3 GiB` free, `3072/3072`) | `375.2 ->` **`463.1 ppts`** (`2.21s`, **+23.4%**) | `324.7 ->` **`463.8 ppts`** (`8.83s`, **+42.8%**) | `38.7` / `36.5 tps` | **`42.3 tok/s`** / **`44.7 tok/s` (`46.7` peak)** |


#### Part B1 & B2 Verified Breakthroughs on MI50 32 GB (150 W)
- **Part B1 — General Non-WMMA Tiled GQA FlashAttention-2 Prefill (`k3_flash_swa_gqa_prefill_fdot2`):** `73 VGPR, 0 spill, 8.5 KB LDS` (`128 v_dot2_f32_f16`, `256 v_fma_mix_f32`, `0 ds_bpermute_b32`, `32x` less HBM2 K/V traffic). Cuts 4K Attention **`3.00x`** (`2,400 -> 802 ms`) with **`64/64` exact greedy token parity** after a 520-token prompt (`--spec-check max|dlogit|=0`):
  - **`SQ-20.strata`:** **`567.1 ppts`** @ 4K (`7.22s`, **+75.4%** vs `323.3 ppts` baseline), **`551.0 ppts`** @ 8K (`14.87s`), and **`633.1 ppts`** @ 4K with `--chunk 4096` (`6.47s`, **+95.8%**!).
  - **`SQ-15.strata`:** **`568.7 ppts`** @ 4K (`7.20s`, **+74.7%**), **`552.5 ppts`** @ 8K (`14.83s`).
  - **`GSQ-RCO IQ3_S.gguf`:** **`567.8 ppts`** @ 4K (`7.21s`, **+74.9%**), **`551.9 ppts`** @ 8K (`14.84s`).
- **Part B2 — Qwen `strata 0.1.70` `tune_rocblas` & `STRATA_ROCBLAS_TUNING` (`STRATA_HIP_GFX906`):** Unlocked `STRATA_ROCBLAS_AVAILABLE=1`, `tune_rocblas`, and `hip_prefill_rocblas_gemm` (`HIPBLAS_V2` for ROCm 6.x). Calibrated **`85/112`** MI50 32 GB `rocBLAS 4.1.2` FP16-out shapes (`T = 256..32768`) achieving **`1.05x` up to `3.81x`** per-GEMM speedups (opt-in via `STRATA_HIP_PROMPT_F16=1 STRATA_ROCBLAS_TUNING=<file>`).

#### Optional Part A rocBLAS HSS Autotune Environment Variables (`ink_hip_blaslt.hpp`)
- `STRATA_ROCBLAS_AUTOTUNE=2` + `STRATA_ROCBLAS_TUNING=<file.txt>`: Eagerly sweeps `rocblas_gemm_ex_get_solutions` for MoE HSS shapes (`W13 2304x2304`, `W2 2304x1152`), validates every candidate with 4-layer verification (`rel_l2 <= 1e-4`, 4 KiB canary guard bands, `NaN/Inf`, odd-token check, `min_gain >= 1.05`), and writes an atomic `STRATA_ROCBLAS_TUNING_V1` cache locked to GPU arch + `sramecc` + full rocBLAS version string.
- `STRATA_ROCBLAS_TUNING=<file.txt>` (+ optional `STRATA_ROCBLAS_VERBOSE=1`): Loads verified solution indices at runtime (`0` overhead bypass when unset, automatic 3-refusal / hard-error rollback to `algo=0`, works seamlessly with both `librocblas.so.5` and `librocblas.so.4`).

### 2. Qwen3.8-Flash-Next (`strata 0.1.70`, `IQ3_S`, `--kv int8`, `--kv-resident 6144`, `--pcie-frac 0.2`, `STRATA_ROUTE_TAIL_SKIP=0`)

#### GPU & CPU Kernel Microbenchmarks (150 W GPU / Xeon E5-2673 v4 Node 1)

| Kernel / Workload | Stock Baseline | Patched (`gfx906` + AVX2) | Speedup |
| --- | --- | --- | --- |
| GPU `IQ3_S iq_mmvq` `8192x2560` (`ncols = 1 / 2 / 4 / 8`) | `50.6 / 65.2 / 91.9 / 144.3 us` | **`32.9 / 42.9 / 69.2 / 123.4 us`** | **1.17x – 1.54x** |
| GPU `IQ3_XXS iq_mmvq` `8192x2560` (`ncols = 1 / 2 / 4 / 8`) | `48.3 / 62.8 / 87.6 / 142.7 us` | **`24.2 / 40.4 / 64.1 / 119.3 us`** | **1.20x – 2.00x** |
| GPU `IQ3_S / Q2_0` grouped `EXP_MODE=8` (`m = 1 / 4 / 8`) | `237.0 / 201.1 / 374.5 us` | **`147.1 / 195.8 / 369.7 us`** | **1.61x at `m=1` (-37.9%)** |
| GPU `IQ3_XXS / Q2_0` grouped `EXP_MODE=8` (`m = 1 / 4 / 8`) | `140.0 / 198.5 / 374.5 us` | **`112.8 / 182.7 / 343.5 us`** | **1.09x – 1.24x** |
| GPU `native_bf16.cu` (`mmvf_multi` / `mmvf_rows`) | `49 VGPR spills / 5,010 ds_bpermute` | **`0 spills / 5,010 ds_swizzle`** | Clean 0-spill BF16 |
| CPU AVX2 `IQ4_NL down` (1 thread, `1 / 2` tokens) | `0.212 / 0.322 ms` | **`0.187 / 0.295 ms`** | **1.09x – 1.13x** |
| CPU AVX2 `IQ3_S/IQ4_NL engine` (`1` tok, default env) | `1.453 ms` | **`0.835 ms`** | **1.74x** |
| CPU AVX2 `Q4_K / Q5_1` pool (`18w+1h`, `nt1=0.78`, FNV match) | `0.6142 mean / 0.8195 p90 ms` | **`0.5170 mean / 0.6697 p90 ms`** | **1.19x mean / 1.22x p90** |
| CPU AVX2 `Q4_K / Q8_0` pool (`18w+1h`, `nt1=0.78`, FNV match) | `0.5895 mean / 0.7572 p90 ms` | **`0.5496 mean / 0.7008 p90 ms`** | **1.07x mean / 1.08x p90** |

#### End-to-End `strata_bench` (`Qwen3.8-Flash-Next IQ3_S`, `--kv int8`, `STRATA_ROUTE_TAIL_SKIP=0`)

| Metric | Stock Baseline | Patched (`gfx906` + AVX2) | Change |
| --- | --- | --- | --- |
| **Chat Decode `q1` (exact 38-window match)** | `40.70 tok/s (64.58 ms/win)` | **`41.50 tok/s (63.39 ms/win)`** | **-1.19 ms/win (+0.80 tok/s)** |
| **Chat Decode** median (range / mean, `n=9`) | `35.90 (31.70–40.70 / 35.76) tok/s` | **`35.80–36.60 (32.80–41.50 / 37.11) tok/s`** | **Up to +3.8% mean, 41.5 peak** |
| **Chat TTFT** median (min) | `0.97 s (0.93 s)` | **`0.93–0.94 s (0.86–0.87 s)`** | **-4.1% (-7.5% min)** |
| **Agent Decode** median (range, `n=15`) | `38.40 (34.70–44.80) tok/s` | **`38.30–39.10 (33.80–45.70) tok/s`** | **Up to 45.70 tok/s peak** |
| **1-Client Total** median (peak, `n=3`) | `23.85 (24.36) tok/s` | **`24.07–24.58 (24.52–26.20) tok/s`** | **Up to +3.1% med / +7.6% peak** |
| **4K / 16K Prompt** peak | `569.20 / 598.50 tok/s` | **`567.30 / 596.40 tok/s`** | Parity (`~7.14 s` / `~27.0 s`) |

---


#### End-to-End `strata_bench` on AMD Instinct MI50 32 GB (`Qwen3.8-Flash-Next IQ3_S`, `strata 0.1.70`, `--kv int8`, `--kv-resident 16384`, `13,248` VRAM expert slots = `25.25 GiB`, `94–95.6%` hit rate, 150 W)

| Metric (`--runs 3`, median / range) | `[A]` Strict Parity (`PROMPT_F16=0`) | `[B]` `PROMPT_F16=1` (No Table) | `[C]` `PROMPT_F16=1` + 85-Sol Table | Gain (`[C]` vs `[A]` / `[B]`) |
| --- | --- | --- | --- | --- |
| **Chat Decode** | **`47.00 tok/s`** (`42.2–53.5`) | `45.50 tok/s` (`39.6–52.8`) | `45.20 tok/s` (`40.2–52.1`) | **+28.4% vs 16 GB** (`36.60 -> 47.00`) |
| **Chat TTFT** | `0.70 s` (`0.66–0.78`) | `0.71 s` (`0.65–0.78`) | **`0.69 s`** (`0.66–0.82`) | **-2.8% vs `[B]` / -25.8% vs 16 GB** |
| **4K Prompt** | `450.60 tok/s` (`8.97 s`) | **`573.50 tok/s`** (`7.05 s`) | `569.50 tok/s` (`7.10 s`) | **+26.4% vs `[A]`** |
| **16K Prompt** | `482.20 tok/s` (`33.36 s`) | `625.40 tok/s` (`25.74 s`) | **`628.10 tok/s`** (`630.1` peak, `25.63 s`) | **+30.3% vs `[A]` / +0.4% vs `[B]`** |
| **Agent Turn TTFT** | `7.21 s` (`4.10–13.34`) | `6.26 s` (`3.57–11.34`) | **`5.86 s`** (`3.33–10.89`) | **-18.7% vs `[A]` / -6.4% vs `[B]`** (`5,873 tuned_launches, 0 fallbacks`) |
| **Agent Decode** | `46.40 tok/s` (`42.7–52.5`) | **`46.80 tok/s`** (`40.0–50.7`) | `44.00 tok/s` *(use `--vram-reserve-mib 640`)* | **+19.7% vs 16 GB** |


#### Wave 1 Port Verified on MI50 32 GB (`[D]` = `#2` HIP Adapter Fences/Events/32-lane Votes + `#3` Centralized DPP Shuffles + `#4` `STRATA_MULTI_BLOCK_ARGMAX=1` + `#5b` `STRATA_HC_MIX_H16=1` + `--vram-reserve-mib 640`, `22/22` CTest Parity PASS)
- **Chat Decode:** **`46.30 tok/s`** (`54.0` peak, **+2.4%** vs `[C]`, zero `< 512 MiB` ROCm paging warnings with `1,152 MiB` post-cache free, `13,152` VRAM slots, `95.0–95.8%` hit rate) | **Chat TTFT:** **`0.68 s`** (`0.64 s` min).
- **4K Prompt (exact same corpus):** `569.50 ->` **`608.90 tok/s`** (`614.2` peak, `6.65 s`, **+6.9%** vs `[C]` / **+35.1%** vs `[A]`).
- **16K Prompt (exact same corpus):** `628.10 ->` **`661.00 tok/s`** (`661.5` peak, `24.35 s`, **+5.2%** vs `[C]` / **+37.1%** vs `[A]`).
- **Agent Turn TTFT:** `5.86 ->` **`5.36 s`** (**-8.5%** vs `[C]` / **-25.6%** vs `[A]`; `2.13 s` Turn 0).


#### Wave 2 Bitwise-Exact Port Verified on MI50 32 GB (`[E]` = Wave 1 + `exp_blob` SGPR/`global_load` + `v_perm` `nib_mask` + `STRATA_GR_UP_OCC=1` + `STRATA_MMVQ_XLDS=4` + `STRATA_MMVQ_Q6X4=1`, `28/28` CTest Bitwise Parity PASS)
- **ISA Audit (`iq_kernels.cu`):** `0 flat_load_` across all expert kernels (`41–457` `global_load_` instructions per `native_gu_fused_kernel`, fully decoupled from LDS `lgkmcnt` waits; `100%` bitwise identical).
- **Chat Decode (identical corpus):** `46.30 ->` **`48.60 tok/s`** (**+5.0%** vs Wave 1 `[D]`, **+7.5%** vs pre-Wave 1 `[C]`, **+3.4%** vs `[A] f32`, **+32.8%** vs 16 GB Radeon Pro VII `36.60 tok/s`).
- **Chat TTFT (identical corpus):** `0.68 ->` **`0.67 s`** (**-1.2%** vs `[D]`, **-5.0%** vs `[A]`, **-28.0%** vs 16 GB `0.93 s`).
- **4K & 16K Prompt (identical corpus):** **`605.50 tok/s`** @ 4K (`6.68 s`, **+34.4%** vs `[A]`) and **`660.70 tok/s`** @ 16K (`24.36 s`, **+37.0%** vs `[A]`).
- **Agent Turn TTFT / Decode:** **`5.36 s`** Agent Turn TTFT (**-25.6%** vs `[A]`), **`61.10 tok/s`** Agent Decode *(note: `repo_docs` corpus hash changed after storing new benchmark logs)*.
- **Strict Parity Gate:** **`28/28` applicable CTest Bitwise Parity tests PASS** with `STRATA_GR_UP_OCC=1 STRATA_MMVQ_XLDS=8 STRATA_MMVQ_Q6X4=8 STRATA_MULTI_BLOCK_ARGMAX=1` enabled simultaneously (zero rounding-only regressions).

---


#### Release `v2.0.0` Verified on MI50 32 GB (Wave 1 + Wave 2A Bitwise-Exact + ROCm 7.14 / Ubuntu 24.04 Slim `463 MB` Compressed)
- **Bitwise-Exact Kernel Ports:** `Q6K_R4` (`R=4`), `wave_rows_dot` (`R=2/4`), `strata_imul<M24>` (`__mul24`), 2-op SWAR `sub32` in `native_mmvq.cu` (`0` VGPR spills); `perf/gfx906-adapt-copy` (`STRATA_HIP_ADAPT_KERNEL_COPY=1`) & `perf/gfx906-draft-copy` (`STRATA_ADAPT_COPY_BLOCKS=16`, `STRATA_ADAPT_COPY_BATCH=1`, QSA/verify unrolls); plus `ink_hip_blaslt.hpp` signed `solution_id != 0` support for `rocBLAS 5.5` (`tested=93/93`, up to `1.327x` gain).
- **LM Head `Q6_K` (`STRATA_VERIFY_PROFILE=1`, zero hangs on ROCm 7.14):** **`0.91 ms`** (`573 GB/s` effective HBM2 — **-24.8%** faster than `hboyd2003` ROCm 10.1's `1.21 ms` and **~10x** faster than ROCm 6.1.2's `8.88 ms` TAIL).
- **Qwen3.8-Flash-Next `IQ3_S` (`strata_bench.py --runs 3`, MI50 32 GB 150 W, `numactl` Node 1, `drop_caches`):**
  - **Chat Decode:** **`60.40 tok/s`** med (**`69.0`** peak, **+26.9%** vs `1.0.2-rocm6.1.2`, **+2.9%** vs `C_hboyd_matched`).
  - **Chat TTFT:** **`0.54 s`** (**-19.3%** vs `1.0.2`, **-3.6%** vs `C_hboyd_matched`).
  - **Agent Decode:** **`75.40 tok/s`** med (**`89.3`** peak, **+26.3%** vs `1.0.2`, **+26.7%** vs `C_hboyd_matched`, **+14.1%** vs `D_hboyd_max_ro`).
  - **4K / 16K Prompt:** **`643.50 tok/s`** (`6.28 s`, **+9.5%**) / **`695.30 tok/s`** (`23.16 s`, **+5.5%**) with bundled 85-solution `rocBLAS 5.5.0.cd957402309` table.
- **Docker Footprint:** **`2.31 GB` unpacked / `463 MB` compressed** (`4.7x` smaller than `hboyd2003`'s `2.19 GB` compressed while shipping both `strata` and `strata-inkling`).

#### Release `v2.1.0` Verified on MI50 32 GB (Wave 3 Opt-In RO via `STRATA_G906_FAST_RO=1`, Default OFF = 100% Bitwise Parity)
- **Default (`STRATA_G906_FAST_RO=0` / unset):** 100% identical to `v2.0.0` (`5/5` strict bitwise parity tests PASS, `0` VGPR spills across `native_mmvq.cu.o` and `iq_kernels.cu.o`).
- **Opt-In Max Speed (`STRATA_G906_FAST_RO=1` — enables `steddyman` `DENSE=15`/`DOWN=1`, `MMVQ_IACC=7`/`IACC_XLDS=7`, `STRATA_PROMPT_ATTN_GFX906=1`):**
  - **Chat Decode:** **`60.60 tok/s`** med (**`71.10`** peak, surpassing `D_hboyd_max_ro`'s `70.80` peak) | **Chat TTFT:** **`0.50 s`** (**-6.3%** vs `v2.0.0`, min `0.456 s`).
  - **4K Prompt:** **`669.60 tok/s`** (`6.05 s`, **+4.1%** vs `v2.0.0`, beating `C_hboyd_matched` without MMQ).
  - **16K Prompt:** **`731.90 tok/s`** (`22.00 s`, **+5.3%** vs `v2.0.0`, within **-0.5%** of `D_hboyd_max_ro`'s `735.70` without MMQ/repack).

#### Release `v2.2.1` Verified on MI50 32 GB (Rebased onto Upstream Strata `v0.2.27`, 4 Engines in Slim ROCm 7.14 Image)
- **Full Bare-Metal & Docker Parity (`Ubuntu 24.04 + ROCm 7.14 + Clang 23 + libstdc++ 13`):**
  - **`strata` (`Qwen3.8-Flash-Next`):** `5/5` strict 100% Bitwise Parity CTests PASS (`16.81 s`), `0` VGPR spills, Wave 1/2A + Wave 3 (`STRATA_G906_FAST_RO=1`).
  - **`strata-inkling` (`Inkling-2-Mini v2`):** `librocblas.so.5` (`5.5.0.cd957402309`, `rows=24, tuned=4`), `DFlash 2`, `auto chunk=2048`, `[selfcheck] PASS`.
  - **`strata-q4-lite` (`Qwen4-35B-A3B-Balanced.strata` standalone `engine/src/q4lite/`):** Unlocked hardware `v_dot4_i32_i8` (`240` ops in `q4_moe.cu.o`, `348` ops in `ling32_kernels.cu.o`, `0` spills), Wave64 half-wave shift in `hip_compat/intrinsics.hpp::ballot_sync`, automatic non-WMMA fallback (`opt.moe_tc = 0` on `gfx906`). Fits all `10,240/10,240` experts (`18.20 GiB`) in MI50 32 GB VRAM: **`56.42 tok/s`** plain (`STRATA_Q4_GRAPH=1`), **`61.48 tok/s`** MTP (`--spec 1`, `x1.13`, `1/1 IDENTICAL`), **`60.49 tok/s`** MTP (`--spec 2` + `STRATA_Q4_GRAPH=1`), **`34.89 tok/s`** Loop adapter (`--loop-adapter`).
  - **`strata-q4-gguf` (`-DSTRATA_GEOMETRY=q4_lite`):** Supports Qwen4 GGUF/pack shards with `STRATA_WITH_LOOP=1` and `STRATA_KV_FP8=1` (guarded flash_next-specific `G=12`/`LR=320` kernels via `!defined(STRATA_KV_FP8)`).
  - **`strata-topo` (`mgpu`):** Fixed Clang 23 / libstdc++ 13 incomplete recursive `std::pair<std::string, Value>` in `json_lite.hpp` (`KeyValue`) and added `cudaDevAttrIntegrated`/`KernelExecTimeout` aliases (`758 GB/s` HBM2 measured).

#### Release `v2.2.1` Critical Bugfix & 5-Gate Full-Vocab Quality Audit (Stock `v0.2.27` vs Gemini `v2.2.1` vs `hboyd`)
- **Critical `STRATA_HC_MIX_H16=1` Bugfix (`gemm.hpp`, `gemm.cu`, `prefill.cpp`):** Fixed FP32-as-FP16 buffer corruption in the `gfx906` scaled `Gemm::bf16()` path (`f16_no_widen_` was previously skipped while `gr_mix_r_h16` read FP32 as packed `__half2`), added `unscale_f16_packed_gfx906` + `f16_no_widen_hit()` safety invariant, and unlocked `try_rocblas_f16o` for `gfx906` BF16→FP16 GEMMs (`KL` dropped `3.49 -> 0.106` on stress tokens; **`0.00e+00` / `17/17` WinHash bitwise-identical** to `F16_only`).
- **5-Gate Quality Verification vs Pure Unmodified Upstream `v0.2.27` (`STRATA_DUMP_FIRST_LOGITS` `248,320 × f32` + `--window-hashes` + `needle_bench.py`, MI50 32 GB ROCm 7.14):**
  - **`Gemini_StrictExact` (`F16=0, FAST_RO=0`):** **`20/20` WinHash (`0.00e+00`)**, **`12/12` Bitwise** on real multi-domain prompts (`100%` Top-5, `12/12` Greedy SHA-256), and **`4/4` Bitwise (`0.00e+00`) up to `37,886` tokens** across all 36 GDN recurrent + 12 QSA layers!
  - **`Gemini_Golden_F16` (`F16=1, HC_MIX_H16=1, rocBLAS 5.5, FAST_RO=0`):** **`12/12` Bitwise decode** (`56.2 s`, `+30%` faster than `hboyd_C` `73.2 s`); on batched long-context prefill (`2,652 -> 37,886` tokens): **`KL = 2.82e-04 -> 4.65e-04`**, **`4/4` Top-1**, **`20/20` Top-5**, **`0/4` SureFlip**, **`3/3` Needle 32K FOUND** (`34.0 s` @ `22.8K` vs `48.1 s` for `hboyd_D`).
  - **`Gemini_FastRO` (`STRATA_G906_FAST_RO=1`):** On 12 real prompts: `Med KL = 1.66e-03`, **`98.3%` Top-5** (vs `95.0%` `hboyd_D`), **`0/12` SureFlip** (`51.2 s`); on batched prefill (`2.6K -> 37.9K`): **`KL = 1.43e-04 -> 5.71e-04`** (1.13x–1.98x closer to Stock than `hboyd_D` at every depth!), **`4/4` Top-1**, **`20/20` Top-5**, **`0/4` SureFlip**, **`3/3` Needle 32K FOUND** (`32.4 s` @ `22.8K`, **`+48%` faster** than `hboyd_D`).

#### Release `v2.3.1` Verified on MI50 32 GB (Rebased onto Upstream Strata `v0.2.29` / `0.1.77` + Full MI50 ISA Audit)
- **Upstream `v0.2.29` (`0.1.77`) + `gfx906` HIP Fixes:** Rebased cleanly onto `Niko1221/Strata v0.2.29` (Control `0.1.77`, Qwen4 `0.1.77`, `tree_verify_kernels.cu`, `empty0229-fix`), added `cudaMemset2DAsync`/`cudaMemcpy2DAsync` HIP aliases, and enabled `STRATA_HIP_GFX906` guards on `gdn_deferred_*`, `kv_append_q8_groups`, and `native_qsa_indexer_append_groups`.
- **MI50 (`gfx906`) ISA Audit Wins (100% Bitwise-Exact):**
  - **`strata-q4-lite 0.1.77` (`Qwen4-35B-A3B-Balanced.strata`):** Ported GFX9 DPP + `ds_swizzle_b32` into `hip_compat/intrinsics.hpp` (eliminated `~6,784` `ds_bpermute_b32`), switched `q4_moe.cu` + `ling32_dev.cuh::load_w8` to `address_space(1)` `global_load`, enabled default HIP Graph on `gfx906`, and leveraged **`9,596 × v_dot4_i32_i8`** (`6,192` in `q4_moe`, `2,320` in `q4_hc`, `1,080` in `q4_mtp`): **`60.49 tok/s`** plain (`+11.0%`), **`68.09 tok/s`** MTP `--spec 1` (`1/1 IDENTICAL`, `+10.8%`), **`63.09 tok/s`** MTP `--spec 2` (`1/1 IDENTICAL`), **`36.21 tok/s`** Loop adapter (`+3.8%`).
  - **`strata 0.1.77` & `strata-q4-gguf`:** Fixed Wave64 `__launch_bounds__` in `native_mmvq_multi_kernel` (`20 -> 0` spills across all `1,528` kernels) and `expdec_gu_kernel`/`expdec_down_kernel` (`16 -> 0` active spills); verified `5/5` CTest Bitwise Parity PASS and `STRATA_HC_MIX_H16` **`17/17` WinHash / `0.00e+00`** bitwise parity on `v0.2.29`'s `mixed_out` path.
  - **`strata-inkling 0.1.77`:** Eliminated `24` Clang-23 VGPR spills in `k_moe_grouped_w2` (`[selfcheck] PASS`, **`497.4 ppts` / `46.3 tps`** on `SQ-20.strata`).

#### Release `v2.3.1` Qwen4 GSQ-RCO Max Prefill (`1,265.7 tok/s`), `111.7 tok/s` Exact MTP & Unified Tuning (`Strata v0.2.29` / `0.1.77`)
- **Unified `Qwen3.8 + Qwen4` `rocBLAS 5.5` Tensile Table (`gfx906-rocblas-5.5.0.cd957402309.txt`):** Merged 90 verified `Qwen4` (`q4_lite`) Dense + small-MoE (`T=32..256`, `1.16x–3.46x` gain; non-Tensile `solution=-9` excluded) rows with `Qwen3.8` so one bundled file accelerates both engines automatically.
- **`qsa_prompt_attn_gfx906.cu` Generalized to `G=8` (`Qwen4`):** Unlocked online-softmax FlashAttention for `q4_lite` (`16/2` heads, `--kv int8/fp16`, runtime guarded against `kv_fp8_enabled()`): cut `qsa attn` by `-19.2%` at 4K (`501 -> 405 ms`) and `-267 ms` at 16K (`Top1=OK`, `SureFlip=False`).
- **Native `Q4_K` + Mixed-Dense `mtp_qwen4_rt.py`:** Added native `Q4_K`/`Q5_K`/`Q6_K` pass-through and non-`Q8_0` dense conversion (`q8_0(mat(src))`) to `terminal/tools/mtp_qwen4_rt.py`, enabling direct extraction of `ISTA-DASLab` Shard 1 Dec-7 `blk.40` MTP (`510 MiB` VRAM with `--strip-unused-embd`).
- **Measured `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` on MI50 32 GB (150 W, `100% VRAM`):** **`111.69 tok/s`** Exact MTP `--spec 3` (`100% IDENTICAL`, `67.6%` accept), **`942.4 / 963.9 tok/s`** 4K prefill (`chunk=4096`), **`1,167.8 tok/s`** 16K (`chunk=8192`), **`1,246.2 / 1,265.7 tok/s`** 16K (`chunk=16384`); `STRATA_HC_MIX_H16` verified `14/14 WinHash, 0.00e+00` bitwise on `q4_lite`.
- **New User Guide:** Added [`docs/USER_GUIDE_GFX906.md`](USER_GUIDE_GFX906.md) with step-by-step setup and ready-to-use `active.json` configs for all 4 engines.

#### Release `v2.4.0` Verified on MI50 32 GB (Rebased onto Upstream Strata `v0.2.35` / `0.1.85` One-Engine + `q4s_expert.cu` 0-Spill & Full Bitwise Audit)
- **Upstream `v0.2.35` (`strata 0.1.85`, `strata-inkling 0.1.83`) One-Engine Consolidation (`patches/v2.4.0-v0.2.35.patch`):**
  - Adopted upstream `v0.2.34+` AMD One-Engine architecture (retiring standalone `strata-q4-lite` and `STRATA_QWEN4_ON_MAIN`); one `q4_lite`-geometry `strata` binary (`strata-q4` / `strata-q4-gguf`) runs `.strata` (`Compact`/`Balanced`/`Ultra` + 2-step `Loop` + `MTP.strata`), `GSQ-RCO`, and `UD`.
  - Cleanly merged all 16 `iq_kernels.cu` conflict hunks + `Pass 2A` (`STRATA_G906_GU_FUSED_MINW`) & `Pass 2B` (moved `exp_blob(grp_ptr[g])` `global_load` in `native_down_lds_kernel` and `native_gu_fused_kernel`), `q4_moe.cu` (`int L = 0` + `GlobalAct` + `ld8g`), `native_bf16.cu` (`STRATA_MMVF_ROWS=1` default preserved above `STRATA_Q4_OPT`), `prefill/kernels.cu`, `prefill.cpp`, `gemm.hpp`, `gemm.cu` (`try_hipblaslt_bf16_out` guarded by `STRATA_USE_HIP`), `verify.cpp` (`green_->active()` + `STRATA_FORK_JOIN_EVENT_FLAGS`), and `generate.cpp` (`kbatch`).
- **New `STRATA_HIP_GFX906` Upstream Compatibility Fixes Integrated:**
  - **`#8331` (`engine/cmake/strata_geometry.cmake`):** Added `OR STRATA_HIP_GFX906` to `STRATA_Q4_OPT` so first-pass CMake configures it properly.
  - **`q4_opt.hpp` ODR Fix:** Added `|| defined(STRATA_HIP_GFX906)` to all 3 `STRATA_USE_HIP` guards so `.cpp` and `.cu` translation units agree identically on `q4_opt_enabled()` (`mmvf_rows_parity`: `480` cases / `1,795,608` values, `0` mismatches; `bf16_gemv_parity`: `0` diff both default and under `STRATA_Q4_ARCH=1`).
  - **`#6961` (`dflash2.cpp`, `dflash2.cu`):** Added `|| defined(STRATA_HIP_GFX906)` to all 3 `STRATA_USE_HIP` sites to prevent DFlash 2 runtime `SIGSEGV` on Wave64.
  - **`#4514` (`expert_cache.hpp`, `expert_cache.cpp`):** Enabled `blocking_staging_` across all 6 guards for `STRATA_HIP_GFX906`.
  - **`#7627` (`device.cu`):** `strata-device --list-devices` now reports `arch gfx906, 32.0 GiB, wave64`, fixing automatic Python `parse_hip_devices` detection.
  - **`#4867` (`generate.cpp`):** Enabled Linux `MPOL_LOCAL` (`numa_balancing::keep_scanner_off()`) on `STRATA_HIP_GFX906`, preventing KFD `userptr` queue-eviction stalls (`#29` / `#267`) on dual-socket servers when `kernel.numa_balancing=1`.
  - **`#10217` + HIP Guards (`generate.cpp`, `strata_hip.h`):** Unlocked `STRATA_KV_AUTO_RESIDENT` for `gfx906`, enabled `gpu_pause_ms_self()`, `SessionConfig.backend = "hip"`, `STRATA_PCIE_START=old` default, and added C++ template overloads for `cudaHostGetDevicePointer` / `cudaMallocManaged` (`qsa_append_groups_parity` PASS).
- **New `q4s_expert.cu` (`.strata` One-Engine) `gfx906` Optimization (`0 ULP` / `0` Spills):**
  - Relaxed `k_q4s_grouped_gemv` `__launch_bounds__(128, 6)` -> `(128, 4)` on `gfx906`, eliminating `96 B / 60 B` spills (`0` spills across all `24/24` kernels; `59 / 57` VGPR, `Occ=4`).
  - Added `q4s_exp_blob()` (`readfirstlane` + `address_space(1)` `global_load`) in 4 hot kernels and replaced `__shfl_xor_sync` in `warp_sum` + `fwht128_warp` with 1-cycle GFX9 DPP + `ds_swizzle_b32` (`q4s_parity`: `0 ULP` across all 8 `S_K` codes, MTP, HIP Graph replay #1/#2 & scalar prefill).
- **MI50 32 GB (`ROCm 7.14` / `Clang 23`) Verification Matrix (`v2.4.0`):**
  - **VGPR Spill Audit (`-Rpass-analysis=kernel-resource-usage`):** `0` active spills in `iq_kernels.cu`, `q4s_expert.cu`, `native_bf16.cu`, and `gfx906` default `qsa_decode_attn.cu` (`attn_chunk_kernel<1,false,true,true>`: `45` VGPR, `Occ=5`, `0 B` scratch). Confirmed `#10250` spill (`2060 B`, `256` VGPR, `Occ=1`) occurs only if `STRATA_ATTN_LANECELL=1` is forced — keep **`STRATA_ATTN_LANECELL=0`**.
  - **Qwen4 `quant_quality.py` Bitwise & KL Audit (`GSQ-RCO IQ3_S`, `100% VRAM`):**
    - `exact_nofast` (`EXP_MODE=8`, `EXP_GLOBAL=1`, `MMVF_ROWS=1`, `IQ256_GATHER=1`, `MULTI_BLOCK_ARGMAX=1`, `GR_UP_OCC=1`, `MMVQ_XLDS=4`, `MMVQ_Q6X4=1`) vs safe `ref`: **`10/10` Prompt 100% bitwise** (`0/2,483,200` diff floats, `0` bit flips, `0 ULP`, `KL=0.000000`) and **`4995/4995` Decode 100% exact** (`100.00%` Top-1, `100.00%` Top-5, `max|dlogp|=0.000e+00`, `KL=0.000000`, `9.9–10.0 s` vs `10.9 s` ref).
    - Repeatability (`exact1` vs `exact2`): **`4995/4995` Decode 100% exact** (`0` bit flips).
    - Opt-in `STRATA_G906_FAST_RO=1`: `9.7–9.8 s` (`~103 tok/s`), `PPL 6.238` vs `6.343` (`KL 0.03851`).
    - Bundled `gfx906-rocblas-5.5.0.cd957402309.txt` full verification: **`252/252` GEMM cases PASS** (`0` FAIL, `0` fallbacks, max `rel_l2 = 0.000221`), delivering **+53–65% FP16 prefill** (`217.9 -> 334.5 tok/s` @ 1K).
  - **Qwen3.8-Flash-Next (`strata 0.1.85`):** `5/5` core parity PASS (`iq_multi_parity`, `native_grouped_parity`, `mmvf_rows_parity`, `verify_parity`, `bf16_gemv_parity`).
  - **Inkling-2-Mini v2 (`strata-inkling 0.1.83`):** `24/24` `ink_*_test` PASS, `ink_hip_test` (`OVERALL: PASS`), `--selfcheck PASS` on `Inkling-2-Mini-SQ-20.strata` + `DFlash 2`.
  - **Vision & NemoChonk:** Both `strata-vision` (CPU) and `strata-vision-hip` (`gfx906`) built cleanly; `strata-nemochonk` Wave64 port added in `v2.5.0` below.

#### Release `v2.5.0` Verified on MI50 32 GB (Rebased onto Upstream Strata `v0.2.36.1` / `0.1.88` + First Wave64 `gfx906` Port of `strata-nemochonk`)
- **Upstream `v0.2.36.1` (`0.1.88` `[pp-pool]` staging restore hotfix) + Clean Carry-Forward:** `patches/v2.4.0-v0.2.35.patch` applied with `0` conflicts onto `v0.2.36.1`, preserving all `Qwen4`, `Flash-Next`, `Inkling-2-Mini`, and `Vision` wins, and exported cleanly as `patches/v2.5.0-v0.2.36.1.patch`.
- **New `strata-nemochonk 0.1.88` (`ncx` runtime, `NemoChonk-Nano-95B-A7B` `.strata v3.1`) Wave64 `gfx906` Port & Phase 2A/2B Optimizations:**
  - **Build, Architecture Class & Safety Guards:** Gated `STRATA_WMMA_GFX11` off and enabled `STRATA_HIP_GFX906=1` in `engine/src/nemochonk/hip/CMakeLists.txt`; added dedicated `ArchClass::GFX906` in `ncx_arch.hpp` (`gdp_wy=false`, `trunk_dp=true`, `expert_i8=1`, `wmma_gemm=true`, `grouped_prefill=true`, `hip_lds_tb=true`, `spec_mtp=true`, `spec_gate=0.0`, `default_tmax=1024` + borrowed `pp-pool 4096`, `cpu_on_pool_frac=0.40`); disabled CUDA PDL (`sm_90` false positive) and wired `pp_cls_ok` / `hip_pp_ok` + Linux `MPOL_LOCAL` (`#4867`) in `ncx_main.cu`; disabled VMM probe early on `gfx906` in `ncx_elastic_hip.hpp`.
  - **Zero Active VGPR Spills (`78 -> 0` active spills in `ncx_kernels.cu`):** Moved `hipdedup::k_group_verify_hip`'s 3 local arrays to `__shared__` (`1936 B -> 0 B`, `5` VGPR, `Occ=9`), added `__launch_bounds__(256)` to `k_gemv_q8` (`476 B -> 0 B`), `k_gemv_q8f`, `k_expert_w1/w2/w1q/w2q`, and relaxed `k_gdp_verify_ro` `(128,2)` & `k_gdp_commit` `(256,1)` on `gfx906`.
  - **`gfx906` ISA Kernel Wins (`v_perm_b32`, `v_dot4_i32_i8`, `v_dot2_f32_f16`, 128-bit `global_load`):**
    - Enabled 128-bit non-temporal `ncx_ldcs_u4` (`global_load_dwordx4`) on `__gfx906__` and wired `hipq::launch_h` (`x8` default, `rw=1/2` by shape, `K!=12288`) for single-token trunk decode (`gbench`: `+13..45%`, LM Head **`763 GB/s`** vs `634 GB/s`).
    - Replaced `e2m1x2_4` (`84.3%` of `Ultra` matrices) with native `__builtin_amdgcn_perm`, replaced `S3_K` `16 KB` LDS `lut[4096]` with register `s3_unpack4_g906` (`v_perm_b32`), switched `i2f_fast`/`mx_val` to 1-cycle `v_cvt_f32_i32`, promoted `d.base` via `readfirstlane` + `address_space(1)` `global_load`, raised `k_w1q` (`80/72` VGPR, `Occ=3`, `1.3–2.1 KB` LDS) & `k_w2q<1>` (`62/60` VGPR, `Occ=4`, `RW=1` default): **`kbench` `T=1` `MX/MX` jumped `116` (float) -> `201` (P1) -> `352` (`X16`, `relL2=0.0000`) / `381 GB/s` (`X8`, `3.28x` vs float)**, `mixed` `111 -> 354 GB/s`.
    - Unlocked zero-spill RDNA2 `fdot2` trunk GEMM (`k_gemm_fdot2_64_r2`, `0` spill) and `sdot4` grouped MoE prefill (`NCX_R2_SDOT4=1` default on `gfx906`, `0` spill).
- **MI50 32 GB (`ROCm 7.14` / `Clang 23`) Verification on `NemoChonk-Nano-95B-A7B-Ultra.strata` (`47.22 GiB`, `58.7%` VRAM + `41.3%` RAM, 20 AVX2 threads):**
  - **Unit & Parity Gates:** `nc_unit_test` (`ALL UNIT TESTS: PASS`), `ncx_cpu_expert_test --gpu` on `Ultra.strata` (`ALL 32 experts PASS`, `gpu_relL2 = 1.385e-07`, `cpu-gpu_relL2 = 2.727e-07`), `24/24` `ncx` dedup/fdot2/sdot4 kernels `0 B` scratch.
  - **Throughput (`spec2` + `DMTP-5` + `NCX_HIP_LDS_TB=1`, `3/3` prompts `100%` identical):** **`53.9 tok/s`** plain -> **`77.4 tok/s`** **`DMTP-5`** (**`×1.44`**, `short_gcd` **`84.4 tok/s`**, `ctx_2k` **`83.9 tok/s`**, `code_ring` **`70.0 tok/s`**, `tau=2.22`, `draft=2.02 ms/cycle`); **`374.6 tok/s`** 4K prefill (`2.65x` faster `golden` 2K prefill vs float ref: `20.4 s -> 7.7 s`). *(Further prefill optimization planned for `v2.5.1`.)*
  - **`ncx golden` Quality Audit (`2,126` teacher-forced positions):** Repeatability `x8_sdot4a` vs `x8_sdot4b`: **`2126/2126` (`100.00%` bitwise exact, `0` bit flips, `KL = 0.000000`)**. vs float `ref`: **`99.67%` Top-1**, **`KL mean = 0.000417` / `p99 = 0.007338` / `max = 0.091951`**.
  - **Vision GPU (`NemoChonk-Nano-95B-A7B-Vision.strata`):** `224×224` PNG -> `64` `[IMG]` tokens on MI50 GPU in `1.340 s` (`1.72 GiB` VRAM, `0` spills), accurately identifying image content.

#### Release `v2.5.1` Verified on MI50 32 GB (`strata-nemochonk 0.1.88` Phase 3A–3D Prefill Overdrive: `823.8 tok/s` @ 4K, `928.3 tok/s` @ 16K & Unified X8 DMTP-5 `78.5 tok/s`)
- **Phase 3A — 53 TOPS `sdot4` Trunk Prefill GEMM (`ncx_hip_gemm.cuh`):** Added full-Wave64 `k_hip_xq_i8_w64` (`256` threads, `22–28` VGPR, `Occ=9–10`) and zero-bank-conflict double-buffered `64×64×64` `k_gemm_sdot4_64_g906` (`STRIDE=66`, `2× ds_read_b64`, `GRP=8` L2 swizzle, `0 B` scratch, `78–81` VGPR, `Occ=3`, supporting both `DC_S8` & `DC_S4`; `NCX_G906_PP_SDOT4=0` falls back to `fdot2`). Cut `g_in` **`2.01x`** (`0.300 -> 0.149 ms/tok`, **`24.45 TOPS`** effective), `ffn_dense` `1.93x`, and `mixer_dsa` `1.90x`.
- **Phase 3B & 3C — Bucketed Double-Buffered 2D-Tiled `sdot4` Grouped MoE (`ncx_expert_grouped_hip.inc`, `ncx_expert_grouped.inc`):** Added `k_zq_g906` (`192` threads, `20` VGPR, `Occ=10` — eliminates `256x` redundant W1 quantization) and bucketed `k_expert_w1/w2_g906_2d<16|32|64>` (`0 B` scratch, hoisted double-buffered `MX4` loop, `g906_exp_blob` `global_load`, `0`-LDS `v_perm_b32` `MX4`/`S3_K` unpack, `R_SUBS=2` halving W1 empty grid blocks, plus `d.base == nullptr` skip in `k_expert_act_q8_hip`; `NCX_G906_MOE_2D=0` falls back). Cut `x_w1 + x_w2` **`2.68x`** (`1.275 -> 0.475 ms/tok`).
- **Phase 3C — Full-Wave64 GDP Prefill Scan (`ncx_gdp_prefill.cuh`):** Added `k_gdp_scan_strided_w64` (`dim3(H, 16), 64` threads = full Wave64, `48` VGPR, `Occ=5`, `0 B` LDS, `0 B` scratch, default on `gfx906`), eliminating 50% wasted Wave64 lanes and `22.5 KB` LDS occupancy bottleneck. Cut `g_fast_pp` **`3.92x`** (`0.564 -> 0.143 ms/tok`).
- **Phase 3D — FP16 Tensile `bf16_linear` (`nc_kernels.cu`) & `fdot2` Tile-Max MQA (`ncx_dsa_prefill.cuh`):** Routed `nc_bf16_linear` / `nc_bf16_linear_f32` (`M > 8`) on `gfx906` away from emulated BF16 (`0.75 TFLOPS`) to clamped FP16 Tensile (`CUDA_R_16F` + `CUBLAS_COMPUTE_32F`, `MC=1024`, `NCX_G906_BF16_F16=0` opts out), cutting `moe_router` `-25%`, `dsa_idx` `-16%`, `moe_norm_up` `-42%`; upgraded `k_mqa_prefill_whole_row_portable` on `gfx906` to `fdot2` Q·K + 8-token tile-max online softmax (`47` VGPR, `Occ=5`, `0 B` scratch), cutting `dsa_mqa` `-23.4%` (`0.124 -> 0.095 ms/tok`).
- **Unified X8 Lossless DMTP-5 (`ncx_hip_trunk.cuh`):** Defaulted `NCX_HIP_LDS_X16=0` across `M = 1..8` on `gfx906`, added full-Wave64 `k_dm_prep_i8_w64` (`256` threads) and automatic `RW=2` for LM Head (`N >= 65536`), restoring **`3/3` `100%` identical** `spec2` outputs (`EXIT_CODE=0`) while raising DMTP-5 speed to **`78.5 tok/s`**.
- **MI50 32 GB Verification (`NemoChonk-Nano-95B-A7B-Ultra.strata` `47.22 GiB`, `20` AVX2 threads, `patches/v2.5.1-v0.2.36.1.patch`):**
  - **Prefill (`2.24x` vs `v2.5.0`):** **`823.8 tok/s`** @ 4K (`4.97 s` with `NCX_PROF=1`, `--ctx 8192`, total GPU `2.681 -> 1.180 ms/tok`), **`928.3 tok/s`** @ 16K (`17.65 s`, `--ctx 20480` — `97.1%` of RDNA4 R9700 `956 tok/s` without WMMA/MFMA!), `725.7 tok/s` @ 4K (`--ctx 20480`), plain decode **`54.16 tok/s`** (`0` SSD reads).
  - **`spec2` (`DMTP-5`, `EXIT_CODE=0`, `3/3` identical):** **`78.5 tok/s`** total (**`×1.60`**, `ctx_2k` **`85.1 tok/s`**, `short_gcd` **`81.4 tok/s`**, `code_ring` **`73.3 tok/s`**, `T3=26.02 ms`, `T4=30.10 ms`).
  - **`ncx golden` (`2,126` positions):** Repeatability **`2126/2126` (`100.00%` bitwise exact, `0` bit flips, `KL = 0.000000`)**; vs float `ref`: **`99.72%` Top-1** (`+0.05%` vs `v2.5.0`), **`KL mean = 0.000434` / `max = 0.085756`**.
  - **`nc_unit_test` & `Vision.strata` GPU:** `ALL UNIT TESTS: PASS`; `Vision.strata` `rc=0` (`1.369 s` @ `224×224`).

#### Release `v2.6.0` Verified on MI50 32 GB (Rebased onto Upstream Strata `v0.2.37` / `0.1.89` + `strata-nemochonk` Phase 4 Long-Context Overdrive + Clang 23 Wave64 Fixes)
- **Upstream `v0.2.37` (`0.1.89`) Rebase & Critical `STRATA_HIP_GFX906` Compatibility Fixes (`patches/v2.6.0-v0.2.37.patch`):**
  - **Clang 23 / ROCm 7.14 Wave64 Fix:** Clang 23 removed `__AMDGCN_WAVEFRONT_SIZE` (defining only `__GFX9__` / `__gfx906__`). Added explicit `__GFX9__ || __gfx906__ || STRATA_HIP_GFX906` Wave64 guards in both `engine/include/strata/hip_compat/intrinsics.hpp::ballot_sync` and `engine/src/inkling2/hip/ink_hip_df2.hip.h:2004`.
  - **`v0.2.37` ODR & Architecture Guard Fixes:** Fixed the 104-byte `class Gemm` ODR mismatch (`w8a8_*` fields in `gemm.hpp` causing `SIGSEGV` on exit), blocked `apply_nv_defaults` from misidentifying `gfx906` (`cc 9.0`) as NVIDIA `sm_90 HOPPER` in `generate.cpp`, gated CUDA-only `ad102_qsa_gate_quantize` (`native_mmvq.hpp`, `verify.cpp`), `ad102_qsa_enabled` (`qsa_select.cu`), `shortlist` (`dflash2.cpp`), and `reserve_resident_slab` / `ScheduleScope` (`prefill.cpp`), and enabled AMDGPU TTM 85% `pages_limit` cap (`pinned.cu`) and `route_plan_max_n` (`verify.cpp`) for `STRATA_HIP_GFX906`.
  - **Parity Gates on `0.1.89`:** `q4s_parity` (`0 ULP` across direct, HIP Graph replay #1/#2 & scalar prefill), `iq_multi_parity`, `native_grouped_parity`, `mmvf_rows_parity`, `bf16_gemv_parity`, `gr_parity`, `gdn_parity`, `gr_multi_parity`, `hc_persist_parity`, `elementwise_parity`, `fusions_parity`, `gdn_chunk_layout_test`, and `gfx906_gdn_rec_head` all **PASS**. *(Note on `gdn_chunk_parity`: `state` matches to 1 ULP FP32 `1.49e-8..2.98e-8` and `output norm (FP16)` matches to 1 ULP FP16 `9.72e-4..1.94e-3`; the intermediate `(y)` diff reflects in-place normalized write-back into `d_y` vs raw `yraw_ref` in the test harness and does not affect inference, where downstream `ssm_out` consumes the normalized output.)*
- **`strata-nemochonk 0.1.89` Phase 4A/4B Long-Context Overdrive (`ncx_dsa_prefill.cuh`, `11/11` kernels `0 B` scratch):**
  - **`k_dsa_indexer_scores_g906_fdot2` (`56` VGPR, `Occ=2`, `27.0 KiB` LDS):** `64×64` tiled `v_dot2_f32_f16` Lightning Indexer cuts K-cache HBM2 traffic `64x` (`4.39 TB -> 68.7 GB` @ 64K).
  - **`k_dsa_indexer_scores_dec_g906_fdot2` (`36` VGPR, `Occ=7`, `0 B` LDS):** Register-resident Q decode/verify scorer (`0` barriers, `256` keys/block, 100% row-independent for lossless DMTP-5).
  - **`launch_topk_det_mb_g906` (`5–27` VGPR, `Occ=7–10`, `168.5 KiB` fixed workspace) + Phase 4B bin-1024 register accumulator:** Distributes deterministic `11+11+10`-bit Radix Top-2048 across all `60` CUs and eliminates LDS `atomicAdd` bank storms on `0.0f` scores (`dsa_idx` 64K prefill cut **`2.95x`**: `0.274 -> 0.093 ms/tok`).
  - **MI50 32 GB Measured Long-Context (`NemoChonk-Nano-95B-A7B-Ultra.strata` `47.22 GiB`, `20` AVX2 threads):** **`859.0 tok/s`** @ 32K (`NCX_PROF=1`), **`981.6 tok/s`** @ **64K** (`66.77 s`, surpassing RDNA4 R9700 4K WMMA `956 tok/s`), **`932.3 tok/s`** @ **128K** (`140.59 s`, `43.09 GiB` PCIe); deep decode **`49.57 tok/s`** @ 64K and **`48.28 tok/s`** @ 128K (`0` SSD reads); **`78.2 tok/s`** DMTP-5 (`×1.60`, `3/3` identical @ 4K), **`71.1 tok/s`** (`×1.73`, `58/58` identical @ 12K with `NCX_EXP_I8=2`); `MB_TOPK=1 vs 0` **`64/64` 100% bit-exact** @ 12K; `ncx golden` 12K (`IDX_FDOT2`): **`12,288/12,288` (`100.00%` Top-1), `KL mean = 0.000013`**.
- **MI50 32 GB Measured `Qwen4-35B-A3B` Unified One-Engine (`strata 0.1.89`, `100% VRAM`, `--kv int8`, non-repeating ChatML prompts):**
  - **`GSQ-RCO-IQ3_S` (`3.50 bpw`, `~15.6 GiB` free):** **`1,232.2 / 1,256.7 tok/s`** @ 4K (`FAST_RO=0/1`) and **`1,355.1 tok/s`** @ 16K (`--prefill 8192`, `FAST_RO=1`); **`58.44 tok/s`** plain -> **`95.02 tok/s`** (`FAST_RO=0`, `128/128` exact) / **`102.73 tok/s`** (`FAST_RO=1`) @ 4K and **`101.80 tok/s`** @ 16K MTP `--spec 3`.
  - **`GSQ-RCO-Q4_K_S` (`4.50 bpw`, `~11.0 GiB` free):** **`1,086–1,093 / 1,109.9 tok/s`** @ 4K (`FAST_RO=0/1`) and **`1,247.4 tok/s`** @ 16K (`--prefill 8192`, `FAST_RO=1`); **`54.53 tok/s`** plain -> **`97.65 tok/s`** (`draft_vocab.bin`, `128/128` exact) / **`98.97 tok/s`** (`draft_vocab_en.bin`, `2.501 ms/round`, `610 MiB`, **`128/128` exact**) / **`101.14 tok/s`** (`--spec 4 --spec-min-p 0.5`) @ 4K, and **`89.59 tok/s`** @ 16K.
  - **`Balanced.strata` (One-Engine `Q4S`, `~9.6 GiB` free) & `Loop T=2`:** **`468.0 / 476.2 tok/s`** @ 4K/16K prefill; **`43.42 tok/s`** plain -> **`63.72 tok/s`** @ 4K & **`69.45 tok/s`** @ 16K MTP `--spec 3` (`FAST_RO=0`, exceeding standalone `0.1.77`); **`Loop T=2` (`#10734` Gate) PASS (`rc=0`)** at `318.5 tok/s` PP / `27.20 tok/s` decode.

## Environment Variables Reference (`STRATA_*` on AMD `gfx906`)

All rounding-divergent (Wave 3) kernels are **OFF by default** so `v2.2.0` (`v2.1.0+`) preserves **100% Bitwise Parity** out of the box. Individual sub-flags always override the master switch `STRATA_G906_FAST_RO`.

### 1. Master Switch & Opt-In Rounding-Only (Wave 3 — Default OFF)

| Variable | Default (`gfx906`) | Parity | Effect | Recommendation |
| --- | --- | --- | --- | --- |
| `STRATA_G906_FAST_RO` | `0` (OFF) | Rounding-only when `1` | Master switch enabling all Wave 3 opt-in RO kernels (`DENSE=15`, `DOWN=1`, `IACC=7`, `IACC_XLDS=7`, `PROMPT_ATTN=1`) unless individually overridden. | **`0`** for strict 100% bitwise reproducibility/testing; **`1`** for maximum daily throughput on Qwen3.8-Flash-Next. |
| `STRATA_G906_DENSE` | `0` (`15` if `FAST_RO=1`) | Rounding-only | `steddyman` Wave64 dense GEMVs (`1`/`all`=Q6_K,Q4_K,Q5_K,IQ4_XS; or comma list) for `n_in <= 4096` (2560-input projections, heads). | **OFF** for strict parity; **ON (`1`)** via `STRATA_G906_FAST_RO=1` for peak decode speed. |
| `STRATA_G906_DOWN` | `0` (`1` if `FAST_RO=1`) | Rounding-only | `steddyman` whole-block expert down-projection (`1`/`iq4nl` = IQ4_NL; `all`/`3` = IQ4_NL + Q2_0). | **OFF** for strict parity; **`1` (`iq4nl`)** via `FAST_RO=1` (keep Q2_0 off as it benches equal/slower). |
| `STRATA_MMVQ_IACC` | `0` (`7` if `FAST_RO=1`) | Rounding-only | Integer-accumulating Wave64 MMVQ (`1`/`all`/`7`=Q6_K,Q4_K,Q5_K) covering `n_in = 6144` projections (`ssm_out`, `attn_output`, QSA out) skipped by `G906_DENSE`. | **OFF** for strict parity; **ON (`1`/`7`)** via `FAST_RO=1` (biggest win on `Q4_K`/`Q5_K`/`Q6_K` & 6144-wide projections). |
| `STRATA_MMVQ_IACC_XLDS` | `0` (`7` if `FAST_RO=1`) | Rounding-only | Stages `Q8_1` activation columns in 64 KiB LDS for `STRATA_MMVQ_IACC`. | **ON (`1`)** whenever `STRATA_MMVQ_IACC` is enabled. |
| `STRATA_PROMPT_ATTN_GFX906` | `0` (`1` if `FAST_RO=1`) | Rounding-only | Wave64 online-softmax QSA prompt attention (`qsa_prompt_attn_gfx906.cu`) without split-K scratch/merge. | Verify on your target 4K/16K context; override with `=0` if 4K/16K prefill benchmarks faster on the default path. |

### 2. Bitwise-Exact Decode & Adaptive Swap (Wave 1 + Wave 2A — 100% Bitwise Parity)

| Variable | Default (`gfx906`) | Parity | Effect | Recommendation |
| --- | --- | --- | --- | --- |
| `STRATA_MMVQ_MUL24` | **`1`** (ON) | **100% Bitwise-Exact** | Replaces quarter-rate `v_mul_lo_u32` scale products with full-rate `__mul24` (`v_mul_i32_i24`) in Q4_K/Q5_K/Q6_K MMVQ. | **ON (`1`, default)** — free speedup with 0 bit difference. |
| `STRATA_MMVQ_Q6K_R4` | **`1`** (ON) | **100% Bitwise-Exact** | Uses `R=4` rows/wavefront for `Q6_K` matrices with `n_out >= 10240` at `T >= 2` (248K LM Head, GDN qkv, QSA q); paired with 2-op SWAR `sub32` (`0.91 ms` LM Head). | **ON (`1`, default)** — eliminates the LM Head bottleneck with 0 bit difference. |
| `STRATA_MMVQ_WAVE_ROWS` | `1` | **100% Bitwise-Exact** | Forces `2` or `4` rows/wavefront across all MMVQ shapes. | Keep default **`1`** (let `STRATA_MMVQ_Q6K_R4=1` apply `R=4` selectively where it wins). |
| `STRATA_MMVQ_XLDS` | `0` | **100% Bitwise-Exact** | Stages `Q8_1` activations in LDS for wave MMVQ calls with `T <= N` columns. | **ON (`4`)** for decode verify windows `T <= 4`. |
| `STRATA_MMVQ_Q6X4` | `0` | **100% Bitwise-Exact** | Runs 4-lane `q6k_wave4_kernel` for `Q6_K` at `T <= N` (beats `IACC` at `T=1`). | **ON (`1`)** (`T=1` only; setting `>=2` drops occupancy on gfx906). |
| `STRATA_GR_UP_OCC` | `0` | **100% Bitwise-Exact** | Occupancy-tuned `gr_up_fast_kernel` for hyper-connection up-projection. | **ON (`1`)**. |
| `STRATA_MULTI_BLOCK_ARGMAX` | `0` | **100% Bitwise-Exact** | Multi-block `argmax_rows_kernel` & `row_top_prob_split_kernel` over 248K vocab logits. | **ON (`1`)** (avoids single-CU 26–30 GB/s bottleneck on MI50). |
| `STRATA_HIP_ADAPT_KERNEL_COPY` | `0` | **100% Bitwise-Exact** | Copies adaptive expert swaps via mapped-read compute kernel instead of SDMA (`#884`), eliminating high-swap contention stalls. | **ON (`1`)** whenever `--adapt-async 1` is active on MI50. |
| `STRATA_ADAPT_COPY_BLOCKS` | `64` | **100% Bitwise-Exact** | Caps the adaptive swap copy kernel grid so swaps do not starve the 48-layer verify graph or MTP draft stream. | **`16`** (or `8–16`) in production with `STRATA_HIP_ADAPT_KERNEL_COPY=1`. |
| `STRATA_ADAPT_COPY_BATCH` | `0` | **100% Bitwise-Exact** | Launches a whole swap round in one batched kernel call (`copy_from_mapped_batch`). | **ON (`1`)** on single-GPU serve without `--adapt-overlap`. |

### 3. Prefill FP16, rocBLAS Autotune & Host CPU Pool

| Variable | Default (`gfx906`) | Parity | Effect | Recommendation |
| --- | --- | --- | --- | --- |
| `STRATA_HIP_PROMPT_F16` | `0` | Small FP16 rounding (KL ~0.049) | Runs 16-bit prompt GEMMs FP16-in / FP16-out through tuned `rocBLAS` (+34–37% prefill speedup). | **ON (`1`)** for production; **`0`** only for strict bitwise comparison. |
| `STRATA_HC_MIX_H16` | `0` | Same as `PROMPT_F16` | Skips FP16→FP32 widen in hyper-connection prefill (safely gated on `m.f16_io`). | **ON (`1`)** when `STRATA_HIP_PROMPT_F16=1`. |
| `STRATA_ROCBLAS_TUNING` | `/tuning` (Docker) | Exact/verified (`rel_l2 < 5e-5`) | Directory or file path for `rocBLAS` solution table (`gfx906-rocblas-5.5.0.cd957402309.txt` / `gfx906-inkling-hss-5.5.0.txt`). | Keep **`/tuning`** (bundled 60-CU `rocBLAS 5.5` tables seeded automatically in 0 s). |
| `STRATA_AUTO_TUNE_ROCBLAS` | `defaults` (Docker) | Verified | Entrypoint mode: `defaults` (seed bundled 60-CU table), `1` (run `tune_rocblas` if missing), `0` (disable). | **`defaults`** on MI50/MI60/Pro VII (60 CUs); **`1`** once if using a custom ROCm/CU count. |
| `STRATA_ROCBLAS_AUTOTUNE` | `0` (`strata-inkling`) | Verified (`rel_l2 < 1e-6`) | Inkling-2-Mini Part A runtime autotuner (`0`=load file, `1`=lazy, `2`=eager all shapes, supports negative `rocBLAS 5.5` solution IDs). | **`0`** with bundled `gfx906-inkling-hss-5.5.0.txt`; run `=2` once if changing ROCm version. |
| `STRATA_DOT_X4` | `1` (Strata `>=0.2.23`) | **100% Bitwise-Exact** | 4-row batched CPU expert dot kernel when `>=2` tokens share an expert. | Leave **`1`** for `IQ3_S`; set **`0`** for **`Q4_K`/`UD-Q4_K_XL`** on pure AVX2 CPUs (e.g. Broadwell-EP) to avoid 11–24% CPU pool slowdown. |

### 4. Diagnostics, Profiling & Memory Safety (`gfx906` + Resizable BAR)

| Variable | Default | Effect | Recommendation |
| --- | --- | --- | --- |
| `STRATA_DECODE_TIMING` | `0` | Logs per-request `strata decode timing:` breakdown (`verify`, `GPU-reach`, `host`, `draft`, `swaps`). | **`0`** in production; **`1`** during benchmarking. |
| `STRATA_VERIFY_PROFILE` | `0` | Logs per-stage GPU timestamps (`head`, `hc`, `VRAM hits`, `router`, `GDN`/`QSA`); disables some fusions (~6% slower). | **`0`** in production; **`1`** for profiling on **ROCm 7.14+** (never use on ROCm 6.1.2). |
| `STRATA_ATTN_LANECELL` | `0` (OFF) | QSA decode attention lane-cell scorer (`S25`). On `q4_lite` / `gfx906` it triggers `#10250` (`256` VGPR, `2060 B` scratch spill, `Occ=1`). | **Keep `0` (OFF)** on `gfx906` so `attn_chunk_kernel<1,false,true,true>` runs at `45` VGPR / `Occ=5` / `0` spill. |
| `STRATA_GFX906_Q4S_GLOBAL` | `1` (ON) | Promotes `grp_ptr[g]` via `readfirstlane` + `address_space(1)` `global_load` in `q4s_expert.cu` (`.strata` One-Engine, `0 ULP` bit-exact). | Leave **`1`** (`0` for A/B). |
| `STRATA_KV_AUTO_RESIDENT` | `1` (ON, `#10217`) | Automatically streams KV (`--kv-resident 32768/16384`) on contexts `>= 64K` when full KV exceeds 25% of free VRAM on non-VMM HIP cards. | Leave **`1`** (explicit `--kv-resident N` always wins; `0` disables). |
| `HSA_ENABLE_SDMA` | ROCm default | Controls ROCm SDMA copy queues on Linux. | Set **`0`** on `gfx906` to prevent intermittent SDMA queue stalls (`#29`/`#267`). |
| `STRATA_HIP_VMM` | Engine default | Controls HIP Virtual Memory Management (`--kv-grow` / elastic KV). | **`0`** recommended on `gfx906` with Resizable BAR enabled (`vmm.cpp` is compiled out on `gfx906`); use static `--kv-resident` instead. |

## Credits, Applied Repositories & Attribution

This branch (`gfx906-opt-0.2.37`, superseding `gfx906-opt-0.2.36.1`) combines original `gfx906` / Broadwell-EP engineering with carefully audited ports from the following repositories and upstream contributions:

1. **Upstream Strata (`https://github.com/Niko1221/Strata`, tag `v0.2.37`, `strata 0.1.89`, `strata-nemochonk 0.1.89`, `strata-inkling 0.1.83`):**
   - Base inference engine, `strata/core/ink_chunk.hpp` (`strata::core::ink_auto_chunk` VRAM-aware chunking policy), `terminal/tools/hip/tune_rocblas.cpp`, `engine/tests/hip/prefill_rocblas_gemm.cpp`, `terminal/tools/strata_bench.py`, and upstream **PR `#5033`** (by `freapsy`, commits `3a8815b4` and `63a105f7`: `address_space(1)` global expert loads, `v_perm` `nib_mask`, `STRATA_GR_UP_OCC`, `STRATA_MMVQ_XLDS`, `STRATA_MMVQ_Q6X4`).
2. **Strata-gfx906-Gemini (`git@github.com:QPhuGit/Strata-gfx906-Gemini`, original optimizations in this repository):**
   - **Inkling-2-Mini (`strata-inkling 0.1.70`):** Non-WMMA tiled `v_dot2_f32_f16` + `v_fma_mix_f32` FlashAttention-2 prefill (`k3_flash_swa_gqa_prefill_fdot2`, `3.00x` faster 4K attention, `567–633 ppts` @ 4K, `551 ppts` @ 8K, `64/64` long-prompt parity), VRAM-aware `ink_auto_chunk` (`auto chunk=2048`), Part A dynamic `librocblas.so.5`/`.so.4` runtime HSS autotuner (`STRATA_ROCBLAS_AUTOTUNE` / `STRATA_ROCBLAS_TUNING_V1` with 4-layer verification & automatic rollback), Wave64 `DFlash 2` (`67.4 tok/s` JSON peak on MI50 32 GB), native lossless `GGUF_RAW` `IQ3_S.gguf` (`3072/3072` experts + LDS codebook `v_cvt_f16_u16`), `PinnedRamArena`, and `k_bf16_fdot2_tiled64`.
   - **Qwen3.8-Flash-Next (`strata 0.1.70`):** `gfx906_dlops.hpp` (`sdot4`/`udot4`/`v_med3_i32`/`v_perm_b32`/`gfx906_sign_nz`/`readfirstlane`), `native_bf16.cu` `49 -> 0` VGPR spill fix, `IQ3_S` `native_gu_fused_kernel` `195 -> 128 VGPR` (2 blocks/CU, `0` spill), `i8_expert.cuh` `v_perm_b32`, **`ROCm/rocBLAS#1529` preload fix** (`rocblas_gemm_ex_get_solutions_by_type` in `engine/src/prefill/gemm.cu` fixing silent `rel_l2 = 21.7` failures on ROCm 6.x / rocBLAS 4.x), `STRATA_HIP_GFX906` CMake enablement of `tune_rocblas` & `hip_prefill_rocblas_gemm` (`HIPBLAS_V2`), and Xeon Broadwell-EP CPU AVX2 cold-expert optimizations (`iq_avx2_rows.inl`, `kq_avx2.cpp`, `native_expert.cpp`, `pool.cpp`).
3. **Harrison Boyd's `gfx906` Strata Fork (`https://github.com/hboyd2003/Strata`, tag `v0.2.22+0.6-gfx906`, author: Harrison Boyd / `hboyd2003`):**
   - Selectively ported **100% Bitwise-Exact** (default) and **Opt-In Wave 3 RO** (`STRATA_G906_FAST_RO=1`, default OFF) improvements adapted cleanly to `v0.2.27`:
     - `perf/gfx906-adapter-correct`: `fence.cuh` one-sided `RELEASE`/`ACQUIRE`/`SYSTEM_RELEASE` fences (avoiding CU L1 invalidation), 32-lane logical warp `__any_sync`/`__all_sync` in `strata_hip.h`, and device-scope `hipEventReleaseToDevice` fork/join events in `verify.cpp`.
     - `perf/gfx906-dpp-shfl`: Centralized compile-time constant DPP / `ds_swizzle` xor-shuffles (`STRATA_GFX906_DPP_SHFL=1`) in `strata_hip.h`.
     - `perf/gfx906-argmax`: Multi-block LM head `argmax_rows` & `row_top_prob_split` (`STRATA_MULTI_BLOCK_ARGMAX=1`) unlocked for `STRATA_HIP_GFX906`.
     - `perf/gfx906-pf-rocblas-h16`: Bit-exact `STRATA_HC_MIX_H16=1` (`set_f16_no_widen` + `gr_mix_r_h16`, additionally safety-gated with `m.f16_io` in Gemini so `PROMPT_F16=0` can never misread FP32 buffers).
     - `perf/gfx906-pr5033` *(upstream PR `#5033` / `freapsy` adaptation)*: `exp_blob()` `address_space(1)` global loads (fused with Gemini's `readfirstlane` SGPR pointer promotion), `nib_mask()` `v_perm_b32`, `STRATA_GR_UP_OCC=1` (`gr_up_occ_kernel` + `gr_up_cm_kernel<2..4>`), `STRATA_MMVQ_XLDS`, and `STRATA_MMVQ_Q6X4`.
     - Commit `6d969bc90`: `strata_kernels_cpu` linker fix in `engine/cmake/strata_gpu_engine.cmake` for `strata-load`, `strata-concurrent`, and `strata-overlap`.
     - `perf/gfx906-decode-kernels` (Bitwise-Exact subset): `Q6K_R4` (`R=4`), `wave_rows_dot`, `strata_imul<M24>` (`__mul24`), and 2-op SWAR `sub32` (`0.91 ms` Q6_K LM Head, `0` spill).
    - `perf/gfx906-adapt-copy` & `perf/gfx906-draft-copy` (Bitwise-Exact): `STRATA_HIP_ADAPT_KERNEL_COPY=1`, `STRATA_ADAPT_COPY_BLOCKS=16`, `STRATA_ADAPT_COPY_BATCH=1`, and QSA/verify unrolls.
    - **Wave 3 Opt-In Rounding-Only (OFF by default; enabled via `STRATA_G906_FAST_RO=1`):** `perf/gfx906-steddyman` (credit: `steddyman/Strata` `ca498662`, `STRATA_G906_DENSE` + `STRATA_G906_DOWN`), `STRATA_MMVQ_IACC` / `STRATA_MMVQ_IACC_XLDS`, and `perf/gfx906-prompt-attn` (credit: `pfandl/strata-gfx906`, `STRATA_PROMPT_ATTN_GFX906`).
  - **Intentionally Excluded (Stability Policy):** `perf/gfx906-kv-grow` (HIP VMM / ReBAR UTCL2 stability risk on `gfx906`) and `serve/dynamic-yarn` remain excluded.
4. **ROCm 7.14 `gfx906` Community Toolchain (`https://github.com/mixa3607/ML-gfx906`, `mixa3607/rocm-gfx906:7.14-complete` & `amdrocm7.14-gfx906`):**
  - Modular TheRock ROCm 7.14 + AMD Clang 23 + `rocBLAS 5.5` (`gfx906` Tensile) runtime powering both bare-metal Ubuntu 24.04 hosts and our `481 MB` slim Docker image.

## Recommended System Tuning & Runtime Flags (Linux / Dual-Socket NUMA)

- **PCIe MaxPayload 256B:** Add `pci=pcie_bus_perf` to `GRUB_CMDLINE_LINUX_DEFAULT` (`11.3 -> 12.5 GB/s` on PCIe 3.0 x16).
- **NUMA & CPU Governor:** Bind with `numactl --cpunodebind=<gpu_node> --preferred=<gpu_node>` and set `performance` governor + `energy_perf_bias=0` on the GPU's NUMA node only (leaving the idle socket on `schedutil` saves ~19 W).
- **Qwen3.8-Flash-Next (`strata`) on 16 GB Card:** Pair `--kv int8` with `--kv-resident 6144 --vram-reserve-mib 448` to keep all `102 slots/layer` (`4896` total) while maintaining `> 512 MiB` free VRAM.
- **Inkling-2-Mini (`strata-inkling`) on 16 GB Card:**
  - **`GSQ-RCO IQ3_S.gguf` + `DFlash 2` (`100% VRAM`, `FP16 KV`):** Place `dflash2.safetensors` alongside the `.gguf` and run normally (`--cpu-threads 18`).
  - **`SQ-15.strata` + `DFlash 2` (`100% VRAM`, `FP16 KV`, `~1.8 GiB` free):** Pass `--vram-experts-gb 11.5 --draft on` (auto-loads with no extra flags on 32 GB MI50/MI60).
  - **`SQ-20.strata` Hybrid:** Pass `--draft off` (keeps `414 MiB` VRAM for experts instead of an unused hybrid drafter; optionally `--vram-experts-gb 11.8` for `16.8 tps` decode).
- **Qwen4-35B-A3B Unified One-Engine (`strata-q4` / `strata-q4-gguf 0.1.85`) on 32 GB Card (MI50 / MI60):**
  - Always set `STRATA_HIP_VMM=0`, `HSA_ENABLE_SDMA=0`, `STRATA_ATTN_LANECELL=0`, and `ulimit -l unlimited` (`--ulimit memlock=-1` in Docker) so the `20.3 GiB` PLE table locks in RAM (`+6%` decode); `MPOL_LOCAL` (`#4867`) is automatically enabled inside `strata` on Linux `gfx906` when `kernel.numa_balancing=1`.
  - Runs **`.strata`** (after one-time local dense conversion via `strata models move-to-main` or `qwen4_strata_to_gguf.py` + `iq_pack.py --compat-bf16` + `qwen4_strata_pack_fix.py --q4s` + `qwen4_mtp_strata_rt.py`), **`GSQ-RCO`**, and **`UD`** on one binary (`--spec 3` for MTP, or `--loop-adapter Qwen4-35B-A3B-Loop.safetensors --loop-passes 2 --loop-coda universal` without `--mtp`).
