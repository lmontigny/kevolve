#!/usr/bin/env bash
# Minimal Linux x86-64 compiler installation for GitHub-hosted runners.
# SHA-256 values from NVIDIA's compute/cuda/redist/redistrib_13.0.2.json.
set -euo pipefail

cuda_root=$(mktemp -d "$RUNNER_TEMP/kevolve-cuda.XXXXXXXX")
install_component() {
  local component=$1 version=$2 digest=$3
  local archive="$cuda_root/$component.tar.xz"
  local path="$component/linux-x86_64/$component-linux-x86_64-$version-archive.tar.xz"
  curl --fail --silent --show-error --location --retry 3 \
    "https://developer.download.nvidia.com/compute/cuda/redist/$path" -o "$archive"
  printf '%s  %s\n' "$digest" "$archive" | sha256sum --check
  tar -xJf "$archive" --strip-components=1 -C "$cuda_root"
}

install_component cuda_nvcc 13.0.88 48e35be3cfbf4b4fbc16828eaec8a7048ee789403049dc409f7b643d6259cf7a
install_component cuda_crt 13.0.88 5a3279a049ffc1cdb951c44cb95206acfdde9e9ae5e87825fc18d7e4a6878bb0
install_component cuda_cudart 13.0.96 25b8071951baba827be1580b841d363464f6ee6c39f48d33a81646f90cc95ed1
install_component cuda_cccl 13.0.85 ed845eae8c1767706b6ee91e40c608a03f6f633551a849b63f7346d32d73ee60
install_component libnvvm 13.0.88 17ef1665b63670887eeba7d908da5669fa8c66bb73b5b4c1367f49929c086353

printf '%s/bin\n' "$cuda_root" >> "$GITHUB_PATH"
printf 'CUDA_ROOT=%s\n' "$cuda_root" >> "$GITHUB_ENV"
