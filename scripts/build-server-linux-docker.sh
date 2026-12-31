#!/bin/bash
# audiocpp_server for Linux x86-64, built in an Ubuntu 22.04 container (glibc 2.35: runs there and on anything newer)
# from the committed HEAD, with the model specs inside (AUDIOCPP_DEPLOYMENT_BUILD), no native CPU flags; the CPU backend
# is built as all per-ISA variants (GGML_CPU_ALL_VARIANTS + GGML_BACKEND_DL), so it runs on any x86-64 — the best
# variant loads at run time by cpuid, a processor without AVX2 takes the baseline module instead of crashing.
#   cuda (default): CUDA 13.3, machine code for sm 75/80/86/89/90/120a and no PTX.
#   cuda12:         CUDA 12.9, machine code for sm 52/60/61/70/75/80/86/89/90/120a and no PTX.
#   vulkan:         Vulkan and the CPU (LunarG Vulkan SDK; the system's Vulkan loader at run time).
#   cpu:            the CPU alone.
# RUNPATH looks beside the program, in ../../models/higgs-engine, where a studio keeps the CUDA 13 runtime, cuBLAS and
# cuFFT, and in ../../models/cuda12-runtime, where it keeps those of CUDA 12.9; libgomp is copied beside the program.
#   scripts/build-server-linux-docker.sh <output folder> [cache folder] [cuda|cuda12|vulkan|cpu]
#   YUE_BUILD_JOBS sets both the Docker CPU limit and the CMake job count.
server_build_jobs() {
  local cores jobs
  if [[ -v YUE_BUILD_JOBS ]]; then
    if [[ ! $YUE_BUILD_JOBS =~ ^[1-9][0-9]*$ ]]; then
      echo "[ERROR] YUE_BUILD_JOBS must be a positive integer without leading zeros" >&2
      return 1
    fi
    printf '%s\n' "$YUE_BUILD_JOBS"
    return
  fi
  cores=$(nproc) || return 1
  if [[ $1 == --inside ]]; then
    jobs=$(( cores * 3 / 4 ))
  else
    jobs=$(( cores * 2 / 3 ))
  fi
  printf '%s\n' "$(( jobs > 0 ? jobs : 1 ))"
}

if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
  return 0
fi
set -euo pipefail

jobs=$(server_build_jobs "${1:-}")
VULKAN_SDK_VERSION="1.4.357.0"

if [ "${1:-}" = "--inside" ]; then
  backend="$2"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q >/dev/null
  apt-get install -y -q --no-install-recommends git ninja-build python3-pip ca-certificates build-essential curl xz-utils perl patchelf ccache >/dev/null
  pip3 install -q "cmake>=3.28" >/dev/null
  if command -v ccache >/dev/null 2>&1; then
    export CCACHE_DIR=/cache/ccache CCACHE_MAXSIZE=20G
    for language in C CXX CUDA; do
      launcher="CMAKE_${language}_COMPILER_LAUNCHER"
      if [[ ! -v $launcher ]]; then
        export "$launcher=ccache"
      fi
    done
  fi
  flags=(-DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_VULKAN=OFF)
  case "$backend" in
    cuda) flags=(-DENGINE_ENABLE_CUDA=ON -DENGINE_ENABLE_CUDA_GRAPHS=ON -DENGINE_ENABLE_VULKAN=OFF -DGGML_CUDA_NCCL=OFF
                 "-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;90-real;120a-real") ;;
    cuda12) flags=(-DENGINE_ENABLE_CUDA=ON -DENGINE_ENABLE_CUDA_GRAPHS=ON -DENGINE_ENABLE_VULKAN=OFF -DGGML_CUDA_NCCL=OFF
                   "-DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets"
                   "-DCMAKE_CUDA_ARCHITECTURES=52-real;60-real;61-real;70-real;75-real;80-real;86-real;89-real;90-real;120a-real") ;;
    vulkan)
      sdk=/cache/vulkansdk-$VULKAN_SDK_VERSION
      if [ ! -x "$sdk/x86_64/bin/glslc" ]; then
        echo "[..] Vulkan SDK $VULKAN_SDK_VERSION"
        mkdir -p "$sdk"
        curl -fsSL "https://sdk.lunarg.com/sdk/download/$VULKAN_SDK_VERSION/linux/vulkansdk-linux-x86_64-$VULKAN_SDK_VERSION.tar.xz" | tar -xJ -C "$sdk" --strip-components=1
      fi
      export VULKAN_SDK="$sdk/x86_64" PATH="$sdk/x86_64/bin:$PATH"
      cp -P "$sdk"/x86_64/lib/VulkanLoader/lib/libvulkan.so* /usr/lib/x86_64-linux-gnu/
      flags=(-DENGINE_ENABLE_CUDA=OFF -DENGINE_ENABLE_VULKAN=ON -DVulkan_LIBRARY=/usr/lib/x86_64-linux-gnu/libvulkan.so) ;;
    cpu) ;;
    *) echo "[ERROR] backend $backend: cuda, cuda12, vulkan or cpu"; exit 1 ;;
  esac
  version=$(git -c safe.directory=/src -C /src rev-parse --short=8 HEAD)
  echo "[..] source $version, $backend"
  rm -rf /cache/src && mkdir -p /cache/src
  git -c safe.directory=/src -C /src archive HEAD | tar -x -C /cache/src
  cd /cache/src
  if [[ ${SPEECH_MAT_ORT:-0} == 1 ]]; then
    echo 'c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9  /ort.tgz' | sha256sum -c -
    mkdir /ort
    tar -xzf /ort.tgz -C /ort --strip-components=1
    mat=cpu
    if [[ $backend == cuda* ]]; then mat=cuda; fi
    flags+=("-DMAT_TTS_ORT_INCLUDE=/ort/include" "-DMAT_TTS_SERVER_BACKEND=$mat")
    # CMake reads the exact commit of the read-only source mounted above.
    export GIT_DIR=/src/.git GIT_WORK_TREE=/src GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=/src
    test "$(git rev-parse --short=8 HEAD)" = "$version"
  fi
  # settings come from this script alone, not from a cache an earlier run left
  rm -rf "/cache/build-$backend/CMakeCache.txt"
  cmake -B "/cache/build-$backend" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DENGINE_ENABLE_OPENMP=ON -DGGML_OPENMP=ON -DENGINE_ENABLE_METAL=OFF -DENGINE_ENABLE_NATIVE_CPU=OFF -DENGINE_ENABLE_LLAMAFILE=ON \
    -DENGINE_BUILD_TESTS=OFF -DAUDIOCPP_DEPLOYMENT_BUILD=ON -DAUDIOCPP_BUILD_NATIVE_MODEL_MANAGER=OFF -DAUDIOCPP_USE_SYSTEM_OPENSSL=OFF \
    -DAUDIOCPP_BUILD_C_API=ON "-DAUDIOCPP_VERSION=$version" -DAUDIOCPP_MODEL_SET=full \
    -DENGINE_ENABLE_CPU_ALL_VARIANTS=ON \
    '-DCMAKE_BUILD_RPATH=$ORIGIN;$ORIGIN/../../models/higgs-engine;$ORIGIN/../../models/cuda12-runtime' "${flags[@]}" >/dev/null
  echo "[..] build"
  cmake --build "/cache/build-$backend" --target audiocpp_server -j "$jobs" 2>&1 | tail -3
  exe=$(find "/cache/build-$backend" -name audiocpp_server -type f -perm -u+x | head -1)
  mkdir -p "/out/$backend"
  cp "$exe" "/out/$backend/audiocpp_server"
  if [[ ${SPEECH_MAT_ORT:-0} == 1 ]]; then
    cp /ort/lib/libonnxruntime.so.1.31.1 "/out/$backend/libonnxruntime.so"
    cp /ort/LICENSE "/out/$backend/LICENSE-onnxruntime"
    cp /ort/ThirdPartyNotices.txt LICENSE "/cache/build-$backend/mat-server.txt" "/out/$backend/"
  fi
  cp "$(gcc -print-file-name=libgomp.so.1)" "/out/$backend/"
  # all-variants: ggml is dynamic now — the CPU backend is per-ISA modules (libggml-cpu-*.so), plus libggml/libggml-base
  # and the GPU backend, all loaded at run time from beside the program (ggml_backend_load_all). Ship every one.
  find "/cache/build-$backend" -name 'libggml*.so*' -exec cp -P -t "/out/$backend/" {} +
  # the CUDA toolkit's folder of the build machine must not reach a user's machine; each shipped binary looks beside itself
  for so in "/out/$backend/audiocpp_server" "/out/$backend"/libggml*.so*; do
    if [ -f "$so" ] && [ ! -L "$so" ]; then
      patchelf --set-rpath '$ORIGIN:$ORIGIN/../../models/higgs-engine:$ORIGIN/../../models/cuda12-runtime' "$so" || true
    fi
  done
  readelf -d "/out/$backend/audiocpp_server" | grep -E 'NEEDED|RUNPATH'
  echo "cpu variants: $(ls "/out/$backend"/libggml-cpu-*.so 2>/dev/null | wc -l)"
  echo "zmm in server exe: $(objdump -d --no-show-raw-insn "/out/$backend/audiocpp_server" | grep -c '%zmm' || true)"
  sha256sum "/out/$backend/audiocpp_server"
  echo "[OK] audiocpp_server ($backend)"
  exit 0
fi

out="${1:?output folder}"
cache="${2:-$HOME/audiocpp-linux2204-cache}"
backend="${3:-cuda}"
repo="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$out" "$cache"
cp "$repo/scripts/build-server-linux-docker.sh" "$out/.build-server-linux-docker.sh"
image=ubuntu:22.04
[ "$backend" = "cuda" ] && image=nvidia/cuda:13.3.1-devel-ubuntu22.04
[ "$backend" = "cuda12" ] && image=nvidia/cuda:12.9.1-devel-ubuntu22.04
jobs_env=()
if [[ -n ${MAT_ORT_ARCHIVE:-} ]]; then
  test -f "$MAT_ORT_ARCHIVE"
  jobs_env+=(-e SPEECH_MAT_ORT=1 -v "$(realpath "$MAT_ORT_ARCHIVE"):/ort.tgz:ro")
fi
if [[ -v YUE_BUILD_JOBS ]]; then
  jobs_env+=(-e "YUE_BUILD_JOBS=$jobs")
fi
docker run --rm --cpus "$jobs" "${jobs_env[@]}" \
  -e CMAKE_C_COMPILER_LAUNCHER -e CMAKE_CXX_COMPILER_LAUNCHER -e CMAKE_CUDA_COMPILER_LAUNCHER \
  -v "$repo:/src:ro" -v "$(cd "$out" && pwd):/out" -v "$cache/$backend:/cache" "$image" bash /out/.build-server-linux-docker.sh --inside "$backend"
