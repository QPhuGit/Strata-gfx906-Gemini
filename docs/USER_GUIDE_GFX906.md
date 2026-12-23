# Strata-gfx906-Gemini — User Guide & Sample Configs (AMD MI50 / Vega 20 `gfx906`)

Practical step-by-step guide covering model preparation, MTP/DMTP-5 drafter setup, and ready-to-use configurations (`active.json`, Docker, and CLI) for all **4 engines** (`strata-nemochonk 0.1.89`, `strata-q4 0.1.89` One-Engine, `strata 0.1.89`, `strata-inkling 0.1.83`) shipped in `qphu/strata-gfx906-gemini:2.6.0` (upstream **Strata `v0.2.37`**, slim ROCm 7.14 image).

---

## 0. Essential Host & Hardware Checklist for AMD MI50 / Vega 20 (`gfx906`)

1. **Lock the 20.3 GiB PLE table in host RAM (`+3–6%` decode speedup):**
   - **Docker:** Always pass `--ulimit memlock=-1`.
   - **Bare-metal Linux:** Run `ulimit -l unlimited` before launching (or set `LimitMEMLOCK=infinity` in your systemd unit).
2. **Pin CPU & RAM to the GPU's NUMA node (dual-socket EPYC / Xeon systems):**
   ```bash
   GPU_NODE="$(cat /sys/class/drm/renderD128/device/numa_node)"
   # Bare-metal: numactl --cpunodebind=${GPU_NODE} --preferred=${GPU_NODE} ...
   # Docker:     --cpuset-cpus="$(cat /sys/devices/system/node/node${GPU_NODE}/cpulist)" --cpuset-mems="${GPU_NODE}"
   ```
3. **Stability & Spill Guardrails on `gfx906`:**
   - Always set **`STRATA_HIP_VMM=0`** (`vmm.cpp` / `--kv-grow` is not used on `gfx906`; `#10217` `STRATA_KV_AUTO_RESIDENT` automatically streams KV on contexts `>= 64K` when needed).
   - Set **`HSA_ENABLE_SDMA=0`** to prevent intermittent SDMA queue stalls (`#29`/`#267`). On dual-socket hosts, `v2.4.0` also integrates PR `#4867` (`MPOL_LOCAL`) for `gfx906` so the kernel's `numa_balancing` scanner does not evict KFD `userptr` queues.
   - Keep **`STRATA_ATTN_LANECELL=0`** on `Qwen4-35B-A3B` to prevent the `#10250` `2060 B` / `256` VGPR register spill in `attn_chunk_kernel<1,true>`.
4. **Choose your accuracy / speed profile:**
   - **Bitwise-Exact Decode (default, `STRATA_G906_FAST_RO=0`):** Verified **`10/10` Prompt 100% bitwise** (`0` bit flips, `0 ULP`) and **`4995/4995` Decode 100% exact** (`KL = 0.000000`) on `Qwen4 GSQ-RCO IQ3_S` with `STRATA_HIP_PROMPT_F16=0`, and **`252/252` GEMM PASS** (`+53–65%` prefill) when enabling `STRATA_HIP_PROMPT_F16=1` + bundled `rocBLAS 5.5` table.
   - **Opt-In Max Speed (`STRATA_G906_FAST_RO=1`):** Enables `steddyman`, `IACC`, and `qsa_prompt_attn_gfx906` (`G=12` for `Qwen3.8` and `G=8` for `Qwen4` `--kv int8/fp16`) — verified `PPL 6.238` vs `6.343` ref on `Qwen4`, and `0` Sure-Word Flips / `3/3` Needle 32K FOUND on `Qwen3.8`.
5. **MTP vs. DFlash 2 for `Qwen4-35B-A3B` on AMD HIP (`v0.2.35` / `v2.4.0`):**
   - Upstream `v0.2.33+` enables **DFlash 2** across AMD cards, and `v2.4.0` includes the `#6961` `STRATA_HIP_GFX906` guard fixes (preventing `SIGSEGV` on Wave64). The **updated `2026-12-07` MTP drafter** (`358–510 MiB` VRAM, `100% IDENTICAL` greedy output) remains the default recommendation for simplicity and on 2-card layer-split (`--pipeline-windows 2`).

---

## 1. `Qwen4-35B-A3B` — `GSQ-RCO IQ3_S` (`strata-q4` / `strata-q4-gguf 0.1.89`) — #1 Recommended for MI50 32 GB

- **Verified on AMD MI50 32 GB (`100% VRAM` `10,240/10,240` experts, `0` swaps):**
  - **Bitwise Quality (`v2.4.0`):** `exact_nofast` (`FAST_RO=0`, `PROMPT_F16=0`) achieves **`4995/4995` Decode 100% exact** (`KL = 0.000000`, `100%` Top-1 & Top-5) and **`10/10` Prompt 100% bitwise** (`0` bit flips, `0 ULP`). Bundled `rocBLAS 5.5` table passes **`252/252` GEMM cases** (`0` fallbacks, **+53–65% prefill**).
  - **Throughput (`--spec 3`, Dec-7 `Q4_K` MTP `510 MiB` VRAM):** Up to **`111.7 tok/s`** Exact MTP decode and **`942–1,266 tok/s`** 4K–16K prefill (`v2.3.1` MI50 32 GB 150 W baseline; `v2.4.0` retains the exact same kernels and tuning table).
- **Why #1 on MI50 32 GB:** Fastest decode and prefill while leaving `~13.5 GiB` of free VRAM for long KV caches (64K–128K+), now using the exact same unified **`strata-q4`** binary as `.strata` tiers.

### 1.1. Download Required Source Files (2 GGUFs + Tokenizer)
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (`16 GB`, Dec 7, 2026+ revision including updated `blk.40` MTP) from `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`.
- `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`21 GB` — **shared across both `.strata` and `GSQ-RCO`**).

*(If you downloaded Shard 1 before December 7, 2026, apply ISTA-DASLab's in-place `mtp-patch/patch_mtp.py` + `mtp-patch-20261207.bin` first so `blk.40` uses the updated Dec-7 MTP weights.)*

### 1.2. One-Time Model & MTP Preparation (`trunk40.gguf` + `pack/` + `mtp-rt/`)
Run on the host (from the repo root) or inside `qphu/strata-gfx906-gemini:2.6.0` (which ships the patched `mtp_qwen4_rt.py` with native `Q4_K` expert pass-through and automatic non-`Q8_0` dense conversion):

```bash
MODEL_DIR=/mnt/nvme/models/q4-35b
OUT_DIR=$MODEL_DIR/gsq-rco-iq3s
mkdir -p "$OUT_DIR"

# 1) Split fused tensors & extract the 40-layer trunk (drops blk.40 MTP from the trunk):
python3 terminal/tools/qwen4_split_gguf.py \
  --gguf "$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
  --out  "$OUT_DIR/trunk40.gguf"

# 2) Build the Strata pack (--compat-bf16):
python3 terminal/tools/iq_pack.py \
  --gguf "$OUT_DIR/trunk40.gguf" \
  --out  "$OUT_DIR/pack" \
  --compat-bf16

# 3) Extract Shard 1's Dec-7 blk.40 MTP (Q4_K experts + Q8_0 dense -> ~497 MB on disk, 510 MiB VRAM):
python3 terminal/tools/mtp_qwen4_rt.py \
  --gguf "$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf" \
  --out  "$OUT_DIR/mtp-rt" \
  --strip-unused-embd
```

### 1.3. Sample Config `q4_gsq_rco_active.json` (for Docker `qphu/strata-gfx906-gemini:2.6.0`)
```json
{
  "exe": "/usr/local/bin/strata-q4",
  "cwd": "/opt/strata",
  "tokenizer": "/models/gsq-rco-iq3s/pack/tokenizer",
  "model_name": "qwen4-35b-a3b-gsq-rco-iq3_s",
  "args": [
    "--pack", "/models/gsq-rco-iq3s/pack",
    "--native", "/models/gsq-rco-iq3s/trunk40.gguf",
    "--ple-gguf", "/models/Qwen4-35B-A3B-PLE-Q8_0.gguf",
    "--mtp", "/models/gsq-rco-iq3s/mtp-rt",
    "--kv", "int8",
    "--max-context", "65536",
    "--kv-resident", "32768",
    "--prefill", "8192",
    "--spec", "3",
    "--expert-cache", "auto",
    "--vram-reserve-mib", "640"
  ],
  "env": {
    "HSA_ENABLE_SDMA": "0",
    "STRATA_HIP_VMM": "0",
    "STRATA_ATTN_LANECELL": "0",
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "STRATA_PREFILL_CPU_SHARE": "0",
    "STRATA_EXP_MODE": "8",
    "STRATA_IQ256_GATHER": "1",
    "STRATA_MULTI_BLOCK_ARGMAX": "1",
    "STRATA_GR_UP_OCC": "1",
    "STRATA_MMVQ_XLDS": "4",
    "STRATA_MMVQ_Q6X4": "1",
    "STRATA_HIP_PROMPT_F16": "1",
    "STRATA_HC_MIX_H16": "1",
    "STRATA_ROCBLAS_TUNING": "/opt/strata/tuning-defaults/gfx906-rocblas-5.5.0.cd957402309.txt",
    "STRATA_G906_FAST_RO": "0"
  }
}
```
> **Tuning tips (`v2.6.0` / `strata 0.1.89` verified on MI50 32 GB, `100% VRAM`):**
> - **MTP draft vocabulary:** Copy `terminal/data/draft_vocab.bin` (`106,299` tokens, `170.3 MiB`, multilingual) into `mtp-rt/draft_vocab.bin`, or pass `--mtp-draft-vocab /opt/strata/data/draft_vocab_en.bin` (`40,525` tokens, `64.9 MiB`, `2.501 ms/round` drafting) for peak English/code speed while staying `128/128` bit-exact.
> - **Best 16K prefill chunk (`--prefill 8192` + `--expert-profile`):** On MI50 32 GB, `--prefill 8192` with a `40x256` profile hits **`1,355.1 tok/s`** (`IQ3_S`) and **`1,247.4 tok/s`** (`Q4_K_S`) at 16K while preserving `100%` VRAM expert residency (`--prefill 16384` is slower on `IQ3_S` and can exceed scratch budget without `--expert-profile`).
> - **`STRATA_G906_FAST_RO=1`:** Boosts `IQ3_S` (`1,256.7 / 1,355.1 tok/s` 4K/16K PP, `102.73 / 101.80 tok/s` MTP) and `Q4_K_S` 4K/16K prefill (`1,109.9 / 1,247.4 tok/s`). Keep `STRATA_G906_FAST_RO=0` on `Balanced.strata` (`69.45 tok/s` @ 16K MTP).
> - `/opt/strata/tuning-defaults/gfx906-rocblas-5.5.0.cd957402309.txt` is a **unified `Qwen3.8 + Qwen4` `rocBLAS 5.5` table** (`202` rows, `174` tuned on `gfx906`) — no separate tuning file is needed.

---

## 1B. `Qwen4-35B-A3B` — `GSQ-RCO Q4_K_S` (`4.50 bpw`, `strata-q4 0.1.89`) — Highest Quality Scalar K-Build for MI50 32 GB

- **Verified on AMD MI50 32 GB (`100% VRAM`, `~11.0 GiB` free @ 32K, `--kv int8`, `draft_vocab_en.bin`):**
  - **Prefill:** **`1,086–1,093 tok/s`** (`FAST_RO=0`) / **`1,109.9 tok/s`** (`FAST_RO=1`) @ 4K; **`1,247.4 tok/s`** @ 16K (`--prefill 8192`, `FAST_RO=1`).
  - **Decode:** **`54.53 tok/s`** plain (`--spec 2`) -> **`97.65 tok/s`** (`draft_vocab.bin`, `128/128` exact) / **`98.97 tok/s`** (`draft_vocab_en.bin`, `610 MiB` MTP, **`128/128` exact**) / **`101.14 tok/s`** (`--spec 4 --spec-min-p 0.5`) @ 4K; **`89.59 tok/s`** @ 16K.
- **Preparation (GGUF route — do NOT run `qwen4_strata_pack_fix.py`):** Same 3 commands as `IQ3_S` above using `Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf` (`20.92 GB`, Dec-7 `blk.40` MTP included) into `$MODEL_DIR/gsq-rco-q4ks/`, then copy `terminal/data/draft_vocab.bin` into `gsq-rco-q4ks/mtp-rt/` (or pass `--mtp-draft-vocab terminal/data/draft_vocab_en.bin`).

---

## 2. `Qwen4-35B-A3B` — `.strata` on Unified One-Engine (`strata-q4 0.1.89`) — 2-Step Loop & `Balanced` Codec

- **One-Engine Migration (`v0.2.34+` / `v2.4.0`):** Standalone `strata-q4-lite` and `STRATA_QWEN4_ON_MAIN` are retired. All `.strata` tiers (`Compact` / `Balanced` / `Ultra`) run directly on **`/usr/local/bin/strata-q4`** (`strata-q4-gguf 0.1.89`) via the **`Q4S`** expert route (`q4s_expert.cu` optimized on `gfx906` to **`0` spills** across `24/24` kernels, `Occ=4`, `0 ULP` `q4s_parity`, 1-cycle DPP FWHT128 + `global_load`).
- **Required files:** `Qwen4-35B-A3B-Balanced.strata` (`22 GB`), `Qwen4-35B-A3B-MTP.strata` (`358 MB`), shared `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`21 GB`), optional `Qwen4-35B-A3B-Loop.safetensors` (`141 MB`), optional `Qwen4-35B-A3B-Vision.strata` (`852 MB`).
- **One-Time Local Conversion (no re-download):** Either run `strata models move-to-main` on an existing saved config, or convert the dense half once into `/models/main/balanced/` using the bundled scripts in `/opt/strata/tools/`:
  - `qwen4_strata_to_gguf.py` -> `Balanced.gguf` (dense weights referencing `Balanced.strata` experts in place)
  - `iq_pack.py --compat-bf16` + `qwen4_strata_pack_fix.py <pack> --q4s --strata <Tier>.strata` -> `pack/` (`native_experts.txt` v6)
  - `qwen4_mtp_strata_rt.py --strata <MTP>.strata --out <mtp/rt>` -> `mtp/rt/` (`format=q4s`, zero experts copy)
  - *(Optional vision)* `qwen4_vision_strata_to_gguf.py --strata Qwen4-35B-A3B-Vision.strata --out <vision/mmproj.gguf>`

### Sample Docker Command (One-Engine `.strata` with MTP or 2-Step Loop)
```bash
docker run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /mnt/nvme/models/q4-35b:/models:ro \
  -e HSA_ENABLE_SDMA=0 \
  -e STRATA_HIP_VMM=0 \
  -e STRATA_ATTN_LANECELL=0 \
  --entrypoint /usr/local/bin/strata-q4 \
  qphu/strata-gfx906-gemini:2.6.0 \
  --pack /models/main/balanced/pack \
  --native /models/main/balanced/Balanced.gguf \
  --native-dense-gguf /models/main/balanced/Balanced.gguf \
  --ple-gguf /models/Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --expert-profile /models/main/balanced/profile.bin \
  --mtp /models/main/balanced/mtp/rt --spec 3 \
  --kv int8 --expert-cache auto --prefill 4096 --max-context 65536 --tokens "1,2,3" --max-new 64
```
*(To enable **2-Step Loop**, replace `--mtp ... --spec 3` with `--loop-adapter /models/Qwen4-35B-A3B-Loop.safetensors --loop-passes 2 --loop-coda universal --spec 2` — use `compact` instead of `universal` for the `Compact` tier.)*

---

## 3. `Qwen3.8-Flash-Next` — `IQ3_S` (`strata 0.1.89`)

- **Measured on AMD MI50 32 GB (`--kv int8`, 5-Gate verified against pure upstream Stock):**
  - **Golden Exact (`STRATA_G906_FAST_RO=0`):** **`69.0 tok/s`** chat · **`643.5 tok/s`** 4K · **`695.3 tok/s`** 16K (`100%` bitwise-exact decode, `KL = 2.8e-4..4.7e-4` up to `37,886` tokens, `3/3` Needle 32K FOUND).
  - **Opt-In FastRO (`STRATA_G906_FAST_RO=1`):** **`71.1 tok/s`** chat (`0.50 s` TTFT) · **`669.6 tok/s`** 4K · **`731.9 tok/s`** 16K (`KL = 1.4e-4..5.7e-4`, `0` Sure-Word Flips, `3/3` Needle 32K FOUND).

### Sample Config `qwen38_active.json`
```json
{
  "exe": "/usr/local/bin/strata",
  "cwd": "/opt/strata",
  "tokenizer": "/data/pack/iq3s-ablit/tokenizer",
  "model_name": "qwen3.8-flash-next-iq3_s",
  "args": [
    "--pack", "/data/pack/iq3s-ablit",
    "--native", "/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf",
    "--ple-gguf", "/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00002-of-00002.gguf",
    "--expert-profile", "/opt/strata/data/expert-profile.bin",
    "--mtp", "/data/mtp/rt",
    "--kv", "int8",
    "--max-context", "32768",
    "--kv-resident", "16384",
    "--prefill", "8192",
    "--spec", "4",
    "--expert-cache", "auto",
    "--vram-reserve-mib", "640"
  ],
  "env": {
    "STRATA_HIP_VMM": "0",
    "STRATA_ROUTE_TAIL_SKIP": "0",
    "STRATA_PREFILL_CPU_SHARE": "0",
    "STRATA_EXP_MODE": "8",
    "STRATA_IQ256_GATHER": "1",
    "STRATA_MULTI_BLOCK_ARGMAX": "1",
    "STRATA_GR_UP_OCC": "1",
    "STRATA_MMVQ_XLDS": "4",
    "STRATA_MMVQ_Q6X4": "1",
    "STRATA_HIP_ADAPT_KERNEL_COPY": "1",
    "STRATA_ADAPT_COPY_BLOCKS": "16",
    "STRATA_ADAPT_COPY_BATCH": "1",
    "STRATA_HIP_PROMPT_F16": "1",
    "STRATA_HC_MIX_H16": "1",
    "STRATA_ROCBLAS_TUNING": "/opt/strata/tuning-defaults/gfx906-rocblas-5.5.0.cd957402309.txt",
    "STRATA_G906_FAST_RO": "0"
  }
}
```

---

## 4. `Inkling-2-Mini v2` (`strata-inkling 0.1.83`)

- **Measured on AMD MI50 32 GB (`FP16 KV`, using bundled `gfx906-inkling-hss-5.5.0.txt`, `[selfcheck] PASS`):**
  - `Inkling-2-Mini-SQ-20.strata`: **`497.4 ppts`** @ 1K · **`565–633 ppts`** @ 4K · **`46.3–51.4 tok/s`** plain · **`55.1–67.4 tok/s`** with `DFlash 2` (`--draft on`).

### Sample Docker Command
```bash
docker run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /mnt/nvme/models/inkling2mini:/models:ro \
  -e STRATA_HIP_VMM=0 \
  -e STRATA_ROCBLAS_TUNING=/opt/strata/tuning-defaults/gfx906-inkling-hss-5.5.0.txt \
  --entrypoint /usr/local/bin/strata-inkling \
  qphu/strata-gfx906-gemini:2.6.0 \
  --bench --draft on --native /models/strata/Inkling-2-Mini-SQ-20.strata --prompt-len 4096 --gen 128
```

---

## 4B. `NemoChonk-Nano-95B-A7B` (`strata-nemochonk 0.1.89`, MI50 32 GB + AVX2 RAM)

- **Verified on AMD MI50 32 GB (`Ultra.strata` `47.22 GiB`, `58.7%` VRAM + `41.3%` pinned RAM, 20 AVX2 threads, `0` active VGPR spills):**
  - **Long-Context Prefill (`v2.6.0` Phase 4 Overdrive):** **`859.0 tok/s`** @ 32K (`NCX_PROF=1`), **`981.6 tok/s`** @ **64K** (`66.77 s` — surpassing RDNA4 R9700 4K WMMA `956 tok/s`), and **`932.3 tok/s`** @ **128K** (`140.59 s`, only `43.09 GiB` PCIe).
  - **Decode & Deep Decode:** **`54.2 tok/s`** plain @ 4K, holding flat at **`49.57 tok/s`** @ **64K** and **`48.28 tok/s`** @ **128K** (`0` SSD reads); **`78.2 tok/s`** **`DMTP-5`** (`×1.60`, `3/3` identical @ 4K), **`71.1 tok/s`** (`×1.73`, `58/58` identical @ 12K with `NCX_EXP_I8=2`).
  - **Quality & Vision:** `60`-CU Top-K **`64/64` 100% bit-exact** @ 12K; `ncx golden` 12K (`IDX_FDOT2`): **`12,288/12,288` (`100.00%` Top-1), `KL mean = 0.000013`**; `NemoChonk-Nano-95B-A7B-Vision.strata` runs natively on MI50 GPU (`1.37 s` @ `224×224`, `1.72 GiB` VRAM).
- **Required files:** `NemoChonk-Nano-95B-A7B-Ultra.strata` (`47.22 GiB`, or `Compact` `35.53 GiB`), optional `NemoChonk-Nano-95B-A7B-DMTP5.strata` (`1.00 GiB`), optional `NemoChonk-Nano-95B-A7B-Vision.strata` (`1.62 GiB`), and `tokenizer/` folder (`tekken.json` + `tokenizer.json` + `chat_template.jinja`).

### Sample Config `nemochonk_ultra_active.json` (for Docker `qphu/strata-gfx906-gemini:2.6.0`)
```json
{
  "arch": "nemochonk",
  "exe": "/usr/local/bin/strata-nemochonk",
  "cwd": "/opt/strata",
  "tokenizer": "/models/tokenizer",
  "model_name": "nemochonk-ultra",
  "args": [
    "--model", "/models/NemoChonk-Nano-95B-A7B-Ultra.strata",
    "--dmtp5", "/models/NemoChonk-Nano-95B-A7B-DMTP5.strata",
    "--vision", "/models/NemoChonk-Nano-95B-A7B-Vision.strata",
    "--vision-mode", "gpu",
    "--ctx", "32768",
    "--cpu-experts", "20"
  ],
  "env": {
    "HSA_ENABLE_SDMA": "0",
    "STRATA_HIP_VMM": "0"
  }
}
```
*(All winning `gfx906` `v2.6.0` flags — `ArchClass::GFX906`, 53 TOPS `sdot4` Trunk + double-buffered 2D-tiled MoE, full-Wave64 GDP scan, `64×64` `fdot2` Lightning Indexer, register-Q decode Indexer, `60`-CU deterministic Radix Top-2048, FP16 Tensile `bf16_linear`, `fdot2` tile-max MQA, `Unified X8` + `k_dm_prep_i8_w64` + `LM Head RW=2`, `spec_mtp=true`, `spec_gate=0.0`, `W2_RW=1`, and Linux `MPOL_LOCAL` `#4867` — are enabled automatically out of the box.)*

---

## 5. Launching the OpenAI-Compatible API Server (Universal Docker Template)

Mount your chosen `active.json` (`q4_gsq_rco_active.json` or `qwen38_active.json`) at `/config/active.json`:

```bash
docker run -d --name strata-mi50 --restart unless-stopped \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --cap-add=SYS_NICE --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -p 8080:8080 \
  -v /mnt/nvme/models/q4-35b:/models:ro \
  -e HSA_ENABLE_SDMA=0 \
  -e STRATA_CONFIG=/config/active.json \
  -v "$PWD/q4_gsq_rco_active.json:/config/active.json:ro" \
  qphu/strata-gfx906-gemini:2.6.0
```

---

## 6. Quick Troubleshooting

| Symptom | Root Cause & Fix |
| --- | --- |
| `PLE table (20.3 GiB) was not locked in RAM` | Pass `--ulimit memlock=-1` to `docker run` or run `ulimit -l unlimited` on bare-metal (`+3–6%` decode speedup). |
| `gate experts are 12, not Q8_0` when extracting `GSQ-RCO` MTP | Use the patched `terminal/tools/mtp_qwen4_rt.py` from `v2.3.1+` (supports native `Q4_K` pass-through + `--strip-unused-embd`). |
| `GSQ-RCO` MTP accepts `0 / N` drafts | Re-extract `mtp-rt` using `v2.3.1+` `mtp_qwen4_rt.py` with `--strip-unused-embd` so non-`Q8_0` dense weights (`Q4_K` in `GSQ-RCO`) are properly converted to `Q8_0`. |
| Low prefill speed (`~515 tok/s`) on `Qwen4 GSQ-RCO` | Increase `--prefill` to `4096` / `8192` / `16384` and verify `STRATA_ROCBLAS_TUNING=/opt/strata/tuning-defaults/gfx906-rocblas-5.5.0.cd957402309.txt` is set (`252/252` verified GEMM cases, `+53–65%` prefill). |
| `strata-q4-lite: not found` / `STRATA_QWEN4_ON_MAIN` ignored | Standalone `strata-q4-lite` was retired in upstream `v0.2.34+` (`v2.4.0`). Point `"exe"` to `/usr/local/bin/strata-q4` (`strata-q4-gguf`) and run `strata models move-to-main` (or the one-time conversion in Section 2). |
| `waiting for the GPU` (`#29` / `#267`) on dual-socket Linux | `v2.4.0` integrates PR `#4867` (`MPOL_LOCAL`) for `gfx906` to prevent KFD `userptr` queue eviction; also set `HSA_ENABLE_SDMA=0` and bind the GPU's local NUMA node (`numactl` / `--cpuset-cpus`). |
| Slow Qwen4 decode attention / register spill (`#10250`) | Keep `STRATA_ATTN_LANECELL=0` on `gfx906` (avoids `2060 B` / `256` VGPR spill in `attn_chunk_kernel<1,true>`). |
