#!/usr/bin/env bash
set -euo pipefail

# First-boot rocBLAS tuning handler for Qwen (strata) FP16 prompt GEMMs:
#   STRATA_AUTO_TUNE_ROCBLAS=defaults (default): seed /tuning with bundled ROCm 6.1.2 table if version matches
#   STRATA_AUTO_TUNE_ROCBLAS=1:                  run tune_rocblas once into /tuning (MI60 64-CU / 300W / custom ROCm)
#   STRATA_AUTO_TUNE_ROCBLAS=0:                  disable auto-seeding / auto-tuning
MODE="${STRATA_AUTO_TUNE_ROCBLAS:-defaults}"
TUNE_DIR="${STRATA_ROCBLAS_TUNING:-/tuning}"

detect_rocblas_ver() {
  python3 - << 'PY_DETECT_EOF' 2>/dev/null || true
import ctypes
rb = None
for lib in ("librocblas.so.5", "librocblas.so.4", "librocblas.so"):
    try:
        rb = ctypes.CDLL(lib)
        break
    except OSError:
        pass
if rb is not None:
    buf = ctypes.create_string_buffer(128)
    if rb.rocblas_get_version_string(buf, 128) == 0:
        print(buf.value.decode().rstrip("."))
PY_DETECT_EOF
}

if [ "${STRATA_HIP_PROMPT_F16:-0}" = "1" ] && [ "$MODE" != "0" ] && [ -d "$TUNE_DIR" ] && [ -w "$TUNE_DIR" ]; then
  RBVER="$(detect_rocblas_ver)"
  if [ -n "$RBVER" ]; then
    TARGET="${TUNE_DIR}/gfx906-rocblas-${RBVER}.txt"
    DEFAULT_SRC="/opt/strata/tuning-defaults/gfx906-rocblas-${RBVER}.txt"
    if [ ! -f "$TARGET" ]; then
      if [ "$MODE" = "1" ]; then
        echo "[strata-docker] First boot: tuning rocBLAS (gfx906, ${RBVER}) -> ${TARGET}" >&2
        /usr/local/bin/tune_rocblas \
          --tokens 256,512,1024,2048,4096,8192,16384,32768 --min-gain 1.05 \
          --tuning-out "${TARGET}.tmp" && mv "${TARGET}.tmp" "$TARGET"
      elif [ "$MODE" = "defaults" ] && [ -f "$DEFAULT_SRC" ]; then
        cp "$DEFAULT_SRC" "$TARGET"
        echo "[strata-docker] Seeded ${TARGET} from bundled 60-CU ROCm 6.1.2 table." >&2
        echo "[strata-docker] Tip: for 64-CU MI60 or 300W TDP, remove ${TARGET} and run with STRATA_AUTO_TUNE_ROCBLAS=1." >&2
      fi
    fi
  fi
fi

exec python3 -m serve.server "$@"
