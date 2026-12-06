#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat << 'USAGE_EOF'
Usage: tools/docker/gfx906/release.sh <MAJOR.MINOR.PATCH> [options]

Options:
  --upstream VER       Upstream Strata version (default: 0.2.23)
  --rocm VER           ROCm version label for tags (default: 7.14)
  --rocm-image IMAGE   Override ROCM_IMAGE build arg (optional)
  --portable ON|OFF    STRATA_PORTABLE build arg (default: ON)
  --image REPO         Docker Hub repository (default: qphu/strata-gfx906-gemini)
  --model-dir DIR      Host directory for Inkling-2-Mini model selfcheck
                       (default: /mnt/nvme/models/inkling2mini)
  --model-rel PATH     Relative model path inside --model-dir
                       (default: strata/Inkling-2-Mini-SQ-20.strata)
  --skip-build         Skip docker build (smoke-test and push existing local tag)
  --skip-tests         Skip GPU smoke tests (not recommended)
  --no-push            Build, smoke-test, and tag locally without docker push
  -h, --help           Show this help message

Examples:
  tools/docker/gfx906/release.sh 1.0.2 --no-push
  tools/docker/gfx906/release.sh 1.0.2
  tools/docker/gfx906/release.sh 1.1.0 --upstream 0.2.24 --rocm 6.1.2
USAGE_EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

SEMVER="$1"
shift

if [[ ! "${SEMVER}" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]; then
  echo "[ERROR] Invalid SemVer '${SEMVER}'. Expected MAJOR.MINOR.PATCH (e.g. 1.0.2)." >&2
  exit 1
fi

MAJOR="${BASH_REMATCH[1]}"
MINOR="${BASH_REMATCH[2]}"
PATCH="${BASH_REMATCH[3]}"

IMAGE="qphu/strata-gfx906-gemini"
UPSTREAM="0.2.23"
ROCM_VER="7.14"
ROCM_IMAGE=""
PORTABLE="ON"
MODEL_DIR="/mnt/nvme/models/inkling2mini"
MODEL_REL="strata/Inkling-2-Mini-SQ-20.strata"
SKIP_BUILD=0
SKIP_TESTS=0
NO_PUSH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --upstream)    UPSTREAM="$2"; shift 2 ;;
    --rocm)        ROCM_VER="$2"; shift 2 ;;
    --rocm-image)  ROCM_IMAGE="$2"; shift 2 ;;
    --portable)    PORTABLE="$2"; shift 2 ;;
    --image)       IMAGE="$2"; shift 2 ;;
    --model-dir)   MODEL_DIR="$2"; shift 2 ;;
    --model-rel)   MODEL_REL="$2"; shift 2 ;;
    --skip-build)  SKIP_BUILD=1; shift ;;
    --skip-tests)  SKIP_TESTS=1; shift ;;
    --no-push)     NO_PUSH=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)
      echo "[ERROR] Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

GIT_COMMIT="$(git rev-parse HEAD)"
STRATA_VERSION="${SEMVER}-strata${UPSTREAM}-rocm${ROCM_VER}"
CANDIDATE_TAG="${IMAGE}:${SEMVER}"

ALL_TAGS=(
  "${SEMVER}"
  "${MAJOR}.${MINOR}"
  "${MAJOR}"
  "${SEMVER}-strata${UPSTREAM}-rocm${ROCM_VER}"
  "v${UPSTREAM}-rocm${ROCM_VER}"
  "latest"
)

echo "============================================================"
echo " Release candidate : ${CANDIDATE_TAG}"
echo " Git commit        : ${GIT_COMMIT}"
echo " Upstream / ROCm   : v${UPSTREAM} / ROCm ${ROCM_VER}"
echo " Portable AVX2     : ${PORTABLE}"
echo " Mode              : skip_build=${SKIP_BUILD} skip_tests=${SKIP_TESTS} no_push=${NO_PUSH}"
echo "============================================================"

# ---- 1. Build candidate image ----
if [[ "${SKIP_BUILD}" -eq 0 ]]; then
  echo ""
  echo ">>> [1/4] Building ${CANDIDATE_TAG} ..."
  BUILD_ARGS=(
    --build-arg "STRATA_COMMIT=${GIT_COMMIT}"
    --build-arg "STRATA_VERSION=${STRATA_VERSION}"
    --build-arg "STRATA_PORTABLE=${PORTABLE}"
  )
  if [[ -n "${ROCM_IMAGE}" ]]; then
    BUILD_ARGS+=(--build-arg "ROCM_IMAGE=${ROCM_IMAGE}")
  fi

  DOCKER_BUILDKIT=1 docker build \
    -f tools/docker/gfx906/Dockerfile \
    "${BUILD_ARGS[@]}" \
    -t "${CANDIDATE_TAG}" \
    .

  docker images "${IMAGE}"
else
  echo ""
  echo ">>> [1/4] Skipping build (--skip-build). Verifying local tag ${CANDIDATE_TAG} ..."
  docker image inspect "${CANDIDATE_TAG}" > /dev/null
fi

# ---- 2. GPU smoke tests on candidate tag (before touching floating tags) ----
if [[ "${SKIP_TESTS}" -eq 0 ]]; then
  echo ""
  echo ">>> [2/4] Running GPU smoke tests on ${CANDIDATE_TAG} ..."

  if [[ ! -e /dev/kfd || ! -e /dev/dri/renderD128 ]]; then
    echo "[ERROR] /dev/kfd or /dev/dri/renderD128 not found on host." >&2
    exit 1
  fi

  KFD_GID="$(stat -c '%g' /dev/kfd)"
  RND_GID="$(stat -c '%g' /dev/dri/renderD128)"
  GPU_FLAGS=(
    --rm
    --device=/dev/kfd
    --device=/dev/dri
    --group-add "${KFD_GID}"
    --group-add "${RND_GID}"
    --ipc=host
    --security-opt seccomp=unconfined
    --ulimit memlock=-1
  )

  echo "--- Test 1/4: strata-device (HIP runtime & gfx906 visibility) ---"
  docker run "${GPU_FLAGS[@]}" \
    --entrypoint /usr/local/bin/strata-device \
    "${CANDIDATE_TAG}"

  echo "--- Test 2/4: strata --help (binary & shared library check) ---"
  docker run "${GPU_ARGS[@]}" --entrypoint sh "${CANDIDATE_TAG}" -c \
    'out=$(/usr/local/bin/strata --help 2>&1 || true); echo "$out" | head -n 5; echo "$out" | grep -q "strata generate"'


  echo "--- Test 3/4: tune_rocblas (Tensile gfx906 + fallback.dat check) ---"
  docker run "${GPU_FLAGS[@]}" \
    --entrypoint /usr/local/bin/tune_rocblas \
    "${CANDIDATE_TAG}" \
    --case 256,2560,2560,2560 --min-gain 1.05 | tail -n 10

  echo "--- Test 4/4: strata-inkling --selfcheck ---"
  if [[ -f "${MODEL_DIR}/${MODEL_REL}" ]]; then
    docker run "${GPU_FLAGS[@]}" \
      -e STRATA_ROCBLAS_VERBOSE=1 \
      -e STRATA_ROCBLAS_TUNING=/opt/strata/tuning-defaults/gfx906-inkling-hss-5.5.0.txt \
      -v "${MODEL_DIR}:/models:ro" \
      --entrypoint /usr/local/bin/strata-inkling \
      "${CANDIDATE_TAG}" \
      --selfcheck --native "/models/${MODEL_REL}"
  else
    echo "[WARN] Model file not found at ${MODEL_DIR}/${MODEL_REL}; skipping strata-inkling --selfcheck."
  fi

    echo "  -> Test 5: strata-q4-lite (.strata), strata-q4-gguf & strata-topo"
  docker run "${GPU_ARGS[@]}" --entrypoint sh "${CANDIDATE_TAG}" -c \
    'test -x /usr/local/bin/strata-q4-lite && test -x /usr/local/bin/strata-q4-gguf && /usr/local/bin/strata-q4-lite --version && /usr/local/bin/strata-topo | head -n 4'
  echo ""
echo "[OK] All GPU smoke tests passed."
else
  echo ""
  echo ">>> [2/4] Skipping GPU smoke tests (--skip-tests)."
fi

# ---- 3. Apply full SemVer tag set ----
echo ""
echo ">>> [3/4] Tagging SemVer aliases from ${CANDIDATE_TAG} ..."
for tag in "${ALL_TAGS[@]}"; do
  if [[ "${tag}" != "${SEMVER}" ]]; then
    docker tag "${CANDIDATE_TAG}" "${IMAGE}:${tag}"
  fi
  echo "  - ${IMAGE}:${tag}"
done

# ---- 4. Push to Docker Hub ----
echo ""
if [[ "${NO_PUSH}" -eq 1 ]]; then
  echo ">>> [4/4] --no-push specified; skipping docker push."
else
  echo ">>> [4/4] Pushing tags to Docker Hub ..."
  for tag in "${ALL_TAGS[@]}"; do
    echo "  Pushing ${IMAGE}:${tag}"
    docker push "${IMAGE}:${tag}"
  done
  echo "[OK] All tags pushed successfully."
fi

echo ""
echo "Suggested Git tag for this release:"
echo "  git tag -a v${SEMVER}-strata${UPSTREAM} -m \"Strata-gfx906-Gemini release ${SEMVER} (Strata v${UPSTREAM}, ROCm ${ROCM_VER})\""
echo "  git push origin v${SEMVER}-strata${UPSTREAM}"
