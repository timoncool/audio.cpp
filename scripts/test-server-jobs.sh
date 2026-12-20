#!/bin/bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd -P)
cd -P "$repo"
builder="$repo/scripts/build-server-linux-docker.sh"
source "$builder"
temporary_dir=$(mktemp -d "$repo/server jobs.XXXXXXXX")
trap 'rm -rf -- "$temporary_dir"' EXIT
fixture=$(cd "$temporary_dir" && pwd -P)
export argv_file="$fixture/docker.argv"
export mock_cores=12

nproc() {
  printf '%s\n' "$mock_cores"
}

docker() {
  printf '%s\0' "$@" > "$argv_file"
}
export -f nproc docker

check_jobs() {
  local cpus=$1 inner=$2
  local out="$fixture/output folder" cache="$fixture/cache folder"
  local -a expected=(run --rm --cpus "$cpus") actual
  if [[ -v YUE_BUILD_JOBS ]]; then
    expected+=(-e "YUE_BUILD_JOBS=$YUE_BUILD_JOBS")
  fi
  expected+=(-e CMAKE_C_COMPILER_LAUNCHER -e CMAKE_CXX_COMPILER_LAUNCHER -e CMAKE_CUDA_COMPILER_LAUNCHER
    -v "$repo:/src:ro" -v "$out:/out" -v "$cache/cpu:/cache" ubuntu:22.04
    bash /out/.build-server-linux-docker.sh --inside cpu)

  : > "$argv_file"
  bash "$builder" "$out" "$cache" cpu
  mapfile -d '' -t actual < "$argv_file"
  if [[ ${#actual[@]} != ${#expected[@]} ]]; then
    printf 'Expected %d Docker arguments, got %d\n' "${#expected[@]}" "${#actual[@]}" >&2
    exit 1
  fi
  for index in "${!expected[@]}"; do
    if [[ ${actual[index]} != "${expected[index]}" ]]; then
      printf 'Docker argument %d: expected %q, got %q\n' "$index" "${expected[index]}" "${actual[index]}" >&2
      exit 1
    fi
  done
  local actual_inner
  actual_inner=$(server_build_jobs --inside)
  if [[ $actual_inner != "$inner" ]]; then
    printf 'Expected %s inner jobs, got %s\n' "$inner" "$actual_inner" >&2
    exit 1
  fi
  echo "OK: cores=$mock_cores jobs=${YUE_BUILD_JOBS-unset} cpus=$cpus inner=$inner"
}

unset YUE_BUILD_JOBS
for invalid in '' 0 -1 01 +1 '1 ' '1.5' '1; echo injected' '$(echo 2)'; do
  export YUE_BUILD_JOBS="$invalid"
  if bash "$builder" "$fixture/bad output" "$fixture/bad cache" cpu 2>"$fixture/error"; then
    echo "Accepted invalid YUE_BUILD_JOBS: '$invalid'" >&2
    exit 1
  fi
  [[ $(<"$fixture/error") == *YUE_BUILD_JOBS* ]]
  [[ ! -e $argv_file && ! -e "$fixture/bad output" && ! -e "$fixture/bad cache" ]]
  if server_build_jobs --inside 2>"$fixture/error"; then
    echo "Accepted invalid inner YUE_BUILD_JOBS: '$invalid'" >&2
    exit 1
  fi
done
echo "OK: invalid job counts rejected before side effects"

export YUE_BUILD_JOBS=1
check_jobs 1 1
export YUE_BUILD_JOBS=2
check_jobs 2 2
unset YUE_BUILD_JOBS
check_jobs 8 9
mock_cores=1
check_jobs 1 1
