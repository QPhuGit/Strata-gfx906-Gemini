# Strata-gfx906-Gemini — User Guide & Sample Configs (AMD MI50 / Vega 20 `gfx906`)

Practical step-by-step guide covering model preparation, MTP drafter extraction, and ready-to-use configurations (`active.json`, Docker, and CLI) for all **4 engines** shipped in `qphu/strata-gfx906-gemini:2.3.1` (upstream **Strata `v0.2.29` / `0.1.77`**, ultra-slim ROCm 7.14 image `~486 MB` compressed).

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
3. **Always set `STRATA_HIP_VMM=0` on `gfx906`** (Vega 20 does not support HIP Virtual Memory Management).
4. **Choose your accuracy / speed profile:**
   - **Bitwise-Exact Decode (default, `STRATA_G906_FAST_RO=0`):** Preserves 100% bitwise-exact decode parity against pure upstream Stock (`0.00e+00` up to `37,886` tokens with `STRATA_HIP_PROMPT_F16=0`; `KL ~2.8e-4` with `STRATA_HIP_PROMPT_F16=1` + `STRATA_HC_MIX_H16=1`).
   - **Opt-In Max Speed (`STRATA_G906_FAST_RO=1`):** Enables `steddyman`, `IACC`, and `qsa_prompt_attn_gfx906` (`G=12` for `Qwen3.8` and `G=8` for `Qwen4` `--kv int8/fp16`) — verified `0` Sure-Word Flips and `3/3` Needle 32K FOUND.
5. **MTP vs. DFlash 2 for `Qwen4-35B-A3B` on AMD HIP:**
   - As of upstream Strata `v0.2.29`, `Qwen4` **DFlash 2** drafting is NVIDIA RTX 20+ only. On AMD MI50 / HIP, use the **updated `2026-12-07` MTP drafter** — it is lightweight (`358–510 MiB` VRAM), lossless (`100% IDENTICAL` greedy output), and natively accelerated on `gfx906`.

---

## 1. `Qwen4-35B-A3B` — `GSQ-RCO IQ3_S` (`strata-q4-gguf 0.1.77`) — #1 Recommended for MI50 32 GB

- **Measured on AMD MI50 32 GB (150 W, `100% VRAM` `10,240/10,240` experts, `0` swaps):**
  - **Decode:** **`111.7 tok/s`** (`--spec 3`, `FAST_RO=0`, `100% IDENTICAL` vs. `60.7 tok/s` plain; Dec-7 `Q4_K` MTP uses only `510 MiB` VRAM and loads in `0.62 s`).
  - **Prefill:** **`942–964 tok/s`** @ 4K (`--prefill 4096`) · **`1,168 tok/s`** @ 16K (`--prefill 8192`) · **`1,246–1,266 tok/s`** @ 16K (`--prefill 16384`).
- **Why #1 on MI50 32 GB:** **`1.68x` faster decode** and **`5.7x` faster 4K prefill** than `.strata` (`strata-q4-lite`), while leaving `~13.5 GiB` of free VRAM for long KV caches (64K–128K+).

### 1.1. Download Required Source Files (2 GGUFs + Tokenizer)
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (`16 GB`, Dec 7, 2026+ revision including updated `blk.40` MTP) from `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`.
- `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`21 GB` — **shared across both `.strata` and `GSQ-RCO`**).

*(If you downloaded Shard 1 before December 7, 2026, apply ISTA-DASLab's in-place `mtp-patch/patch_mtp.py` + `mtp-patch-20261207.bin` first so `blk.40` uses the updated Dec-7 MTP weights.)*

### 1.2. One-Time Model & MTP Preparation (`trunk40.gguf` + `pack/` + `mtp-rt/`)
Run on the host (from the repo root) or inside `qphu/strata-gfx906-gemini:2.3.1` (which ships the patched `mtp_qwen4_rt.py` with native `Q4_K` expert pass-through and automatic non-`Q8_0` dense conversion):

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

### 1.3. Sample Config `q4_gsq_rco_active.json` (for Docker `qphu/strata-gfx906-gemini:2.3.1`)
```json
{
  "exe": "/usr/local/bin/strata-q4-gguf",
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
    "STRATA_HIP_VMM": "0",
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
> **Tuning tips:**
> - Set `"STRATA_G906_FAST_RO": "1"` to enable `qsa_prompt_attn_gfx906` (`G=8`) for maximum prefill (`964 tok/s` @ 4K, `1,266 tok/s` @ 16K).
> - Increase `"--prefill"` from `"8192"` to `"16384"` if your workload frequently sends prompts `>= 16K` tokens.
> - `/opt/strata/tuning-defaults/gfx906-rocblas-5.5.0.cd957402309.txt` is a **unified `Qwen3.8 + Qwen4` `rocBLAS 5.5` table** (`202` rows covering both dense and small-MoE `T=32..256` shapes) — no separate tuning file is needed.

---

## 2. `Qwen4-35B-A3B` — `.strata` (`strata-q4-lite 0.1.77`) — Best for Loop Adapter or `Balanced` Codec

- **Measured on AMD MI50 32 GB (HIP Graph enabled by default on `gfx906`, `9,596 x v_dot4_i32_i8`):**
  - Plain decode: **`60.5 tok/s`** · Dec-7 MTP (`--spec 2`): **`66.5 tok/s`** (`1/1 IDENTICAL`, `step2 = 0.608`) · Loop adapter (`T=2`): **`36.2 tok/s`** · 4K prefill: `168 tok/s`.
- **Required files:** `Qwen4-35B-A3B-Balanced.strata` (`22 GB`), `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (`358 MB`), shared `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`21 GB`), optional `Qwen4-35B-A3B-Loop.safetensors` (`141 MB`).

### Sample Docker Command
```bash
docker run --rm --device=/dev/kfd --device=/dev/dri \
  --group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v /mnt/nvme/models/q4-35b:/models:ro \
  -e STRATA_HIP_VMM=0 \
  --entrypoint /usr/local/bin/strata-q4-lite \
  qphu/strata-gfx906-gemini:2.3.1 \
  --model /models/Qwen4-35B-A3B-Balanced.strata \
  --ple-gguf /models/Qwen4-35B-A3B-PLE-Q8_0.gguf \
  --mtp /models/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata \
  --spec 2 --gen 256
```
*(Add `--loop-adapter /models/Qwen4-35B-A3B-Loop.safetensors` to enable looped inference.)*

---

## 3. `Qwen3.8-Flash-Next` — `IQ3_S` (`strata 0.1.77`)

- **Measured on AMD MI50 32 GB (`--kv int8`, 5-Gate verified against pure upstream Stock):**
  - **Golden Exact (`STRATA_G906_FAST_RO=0`):** **`69.0 tok/s`** chat · **`643.5 tok/s`** 4K · **`695.3 tok/s`** 16K (`100%` bitwise-exact decode, `KL = 2.8e-4..4.7e-4` up to `37,886` tokens, `3/3` Needle 32K FOUND).
  - **Opt-In FastRO (`STRATA_G906_FAST_RO=1`):** **`71.1 tok/s`** chat (`0.50 s` TTFT) · **`669.6 tok/s`** 4K · **`731.9 tok/s`** 16K (`KL = 1.4e-4..5.7e-4`, `0` Sure-Word Flips, `3/3` Needle 32K FOUND).

### Sample Config `qwen38_active.json`
```json
{
  "exe": "/usr/local/bin/strata",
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

## 4. `Inkling-2-Mini v2` (`strata-inkling 0.1.77`)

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
  qphu/strata-gfx906-gemini:2.3.1 \
  --bench --draft on --native /models/strata/Inkling-2-Mini-SQ-20.strata --prompt-len 4096 --gen 128
```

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
  -v "$PWD/q4_gsq_rco_active.json:/config/active.json:ro" \
  qphu/strata-gfx906-gemini:2.3.1
```

---

## 6. Quick Troubleshooting

| Symptom | Root Cause & Fix |
| --- | --- |
| `PLE table (20.3 GiB) was not locked in RAM` | Pass `--ulimit memlock=-1` to `docker run` or run `ulimit -l unlimited` on bare-metal (`+3–6%` decode speedup). |
| `gate experts are 12, not Q8_0` when extracting `GSQ-RCO` MTP | Use the patched `terminal/tools/mtp_qwen4_rt.py` from `v2.3.1+` (supports native `Q4_K` pass-through + `--strip-unused-embd`). |
| `GSQ-RCO` MTP accepts `0 / N` drafts | Re-extract `mtp-rt` using `v2.3.1+` `mtp_qwen4_rt.py` with `--strip-unused-embd` so non-`Q8_0` dense weights (`Q4_K` in `GSQ-RCO`) are properly converted to `Q8_0`. |
| Low prefill speed (`~515 tok/s`) on `Qwen4 GSQ-RCO` | Increase `--prefill` to `4096` / `8192` / `16384` and verify `STRATA_ROCBLAS_TUNING=/opt/strata/tuning-defaults/gfx906-rocblas-5.5.0.cd957402309.txt` is set (`942–1,266 tok/s`). |
