#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat << 'EOF'
Usage: tools/docker/gfx906/release.sh <X.Y.Z> [--no-push] [--no-test] [--repo REPO]

Examples:
  tools/docker/gfx906/release.sh 2.2.1 --no-push
  tools/docker/gfx906/release.sh 2.2.1
EOF
}

if [ $# -lt 1 ]; then usage; exit 1; fi
VER="$1"; shift
if ! echo "$VER" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+$'; then
  echo "[ERROR] Version must be SemVer X.Y.Z (got: $VER)"; exit 1
fi

REPO="qphu/strata-gfx906-gemini"
DO_PUSH=1
DO_TEST=1
DO_BUILD=1
while [ $# -gt 0 ]; do
  case "$1" in
    --no-push) DO_PUSH=0 ;;
    --no-test) DO_TEST=0 ;;
    --skip-build) DO_BUILD=0 ;;
    --repo)    REPO="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "[ERROR] Unknown option: $1"; usage; exit 1 ;;
  esac
  shift
done

MAJOR="$(echo "$VER" | cut -d. -f1)"
MINOR="$(echo "$VER" | cut -d. -f2)"
IMG_EXACT="${REPO}:${VER}"
IMG_MINOR="${REPO}:${MAJOR}.${MINOR}"
IMG_MAJOR="${REPO}:${MAJOR}"
IMG_LATEST="${REPO}:latest"
COMMIT="$(git rev-parse HEAD)"

if [ "$DO_BUILD" -eq 1 ]; then
echo ">>> [1/4] Building ${IMG_EXACT} (commit ${COMMIT:0:10}) ..."
DOCKER_BUILDKIT=1 docker build \
  -f tools/docker/gfx906/Dockerfile \
  --build-arg STRATA_COMMIT="${COMMIT}" \
  --build-arg STRATA_VERSION="v${VER}" \
  --build-arg STRATA_PORTABLE=ON \
  -t "${IMG_EXACT}" \
  .

docker images "${REPO}" | grep -E "REPOSITORY|${VER}"
else
  echo ">>> [1/4] Skipping build (--skip-build), using existing ${IMG_EXACT}"
fi

if [ "$DO_TEST" -eq 1 ]; then
  echo ""
  echo ">>> [2/4] Running 6 GPU smoke tests on ${IMG_EXACT} ..."
  KFD_GID="$(stat -c '%g' /dev/kfd)"
  RND_GID="$(stat -c '%g' /dev/dri/renderD128)"
  GPU_ARGS=(
    --rm --device=/dev/kfd --device=/dev/dri
    --group-add "${KFD_GID}" --group-add "${RND_GID}"
    --cap-add=SYS_NICE --ipc=host --security-opt seccomp=unconfined --ulimit memlock=-1
  )

  echo "--- Test 1/6: strata-device ---"
  docker run "${GPU_ARGS[@]}" --entrypoint /usr/local/bin/strata-device "${IMG_EXACT}"

  echo "--- Test 2/6: strata binary & shared libs ---"
  docker run "${GPU_ARGS[@]}" --entrypoint sh "${IMG_EXACT}" -c \
    'out=$(/usr/local/bin/strata --help 2>&1 || true); echo "$out" | head -n 5; echo "$out" | grep -q "strata generate"'

  echo "--- Test 3/6: tune_rocblas (Tensile gfx906) ---"
  docker run "${GPU_ARGS[@]}" --entrypoint /usr/local/bin/tune_rocblas "${IMG_EXACT}" --case 256,2560,2560,2560

  echo "--- Test 4/6: strata-inkling ---"
  if [ -f "/mnt/nvme/models/inkling2mini/strata/Inkling-2-Mini-SQ-20.strata" ]; then
    docker run "${GPU_ARGS[@]}" \
      -v /mnt/nvme/models/inkling2mini:/models:ro \
      -e STRATA_ROCBLAS_TUNING=/opt/strata/tuning-defaults/gfx906-inkling-hss-5.5.0.txt \
      --entrypoint /usr/local/bin/strata-inkling "${IMG_EXACT}" \
      --selfcheck --native /models/strata/Inkling-2-Mini-SQ-20.strata | tail -n 10
  else
    docker run "${GPU_ARGS[@]}" --entrypoint sh "${IMG_EXACT}" -c 'test -x /usr/local/bin/strata-inkling && ldd /usr/local/bin/strata-inkling | grep -q libamdhip64'
  fi

  echo "--- Test 5/6: strata-q4 (one-engine), strata-device arch, strata-vision & strata-topo ---"
  docker run "${GPU_ARGS[@]}" --entrypoint sh "${IMG_EXACT}" -c \
    'test -x /usr/local/bin/strata-q4-gguf && test -x /usr/local/bin/strata-q4 && /usr/local/bin/strata-q4 --version | grep -q "0.1.88" && /usr/local/bin/strata-device --list-devices | grep -q "arch gfx906" && test -x /usr/local/bin/strata-vision && /usr/local/bin/strata-topo | head -n 4'

  echo "--- Test 6/6: strata-nemochonk (0.1.88, Wave64 gfx906) ---"
  if [ -f "/mnt/nvme/models/Nemochonk-nano/NemoChonk-Nano-95B-A7B-Ultra.strata" ]; then
    docker run "${GPU_ARGS[@]}" \
      -v /mnt/nvme/models/Nemochonk-nano:/models:ro \
      -e HSA_ENABLE_SDMA=0 \
      --entrypoint sh "${IMG_EXACT}" -c \
      '/usr/local/bin/strata-nemochonk --version | grep -q "0.1.88" && /usr/local/bin/strata-nemochonk --info /models/NemoChonk-Nano-95B-A7B-Ultra.strata | head -n 6'
  else
    docker run "${GPU_ARGS[@]}" --entrypoint sh "${IMG_EXACT}" -c \
      'test -x /usr/local/bin/strata-nemochonk && /usr/local/bin/strata-nemochonk --version | grep -q "0.1.88" && ldd /usr/local/bin/strata-nemochonk | grep -q libamdhip64'
  fi

  echo "[OK] All 6 GPU smoke tests passed."
fi

echo ""
echo ">>> [3/4] Tagging 4 clean SemVer aliases from ${IMG_EXACT} ..."
for tag in "${IMG_MINOR}" "${IMG_MAJOR}" "${IMG_LATEST}"; do
  docker tag "${IMG_EXACT}" "${tag}"
done
printf "  - %s\n" "${IMG_EXACT}" "${IMG_MINOR}" "${IMG_MAJOR}" "${IMG_LATEST}"

if [ "$DO_PUSH" -eq 1 ]; then
  echo ""
  echo ">>> [4/4] Pushing 4 tags to Docker Hub ..."
  for tag in "${IMG_EXACT}" "${IMG_MINOR}" "${IMG_MAJOR}" "${IMG_LATEST}"; do
    echo "  Pushing ${tag}"
    docker push "${tag}"
  done
  echo "[OK] All 4 tags pushed successfully."
else
  echo ">>> [4/4] Skipping push (--no-push)."
fi
