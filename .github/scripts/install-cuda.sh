#!/usr/bin/env bash
# Minimal Linux x86-64 compiler installation for GitHub-hosted runners.
# SHA-256 values from NVIDIA's compute/cuda/redist/redistrib_<version>.json.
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

case ${1:-13.0.2} in
  13.0.2)
    install_component cuda_nvcc 13.0.88 48e35be3cfbf4b4fbc16828eaec8a7048ee789403049dc409f7b643d6259cf7a
    install_component cuda_crt 13.0.88 5a3279a049ffc1cdb951c44cb95206acfdde9e9ae5e87825fc18d7e4a6878bb0
    install_component cuda_cudart 13.0.96 25b8071951baba827be1580b841d363464f6ee6c39f48d33a81646f90cc95ed1
    install_component cuda_cccl 13.0.85 ed845eae8c1767706b6ee91e40c608a03f6f633551a849b63f7346d32d73ee60
    install_component libnvvm 13.0.88 17ef1665b63670887eeba7d908da5669fa8c66bb73b5b4c1367f49929c086353
    ;;
  13.4.3)
    install_component cuda_nvcc 13.4.92 60998f40cc9df5826b2a846e2dcc328133fbc5ef539398ce0a21cf5dcac7193d
    install_component cuda_crt 13.4.92 c969e61ded12dbf0cf20ace72867f1622ec0e8ea1e1d305e27761012025f7aaa
    install_component cuda_cudart 13.4.92 0ac5dbc538d04e9983bc493b410cce4b459e1ee9f5f6654b6464ef7b3e14a8b5
    install_component cccl 13.3.4.3.1 6b7516074f42f80dd3feb9c11318c8e1c5ab56cdd9f18fff4c5ace2e7e0a8209
    install_component libnvvm 13.4.92 0e619cf3d5b27f7c812665599ca9761fc296e56129b24a85d822a5d8a1a3bd75
    ;;
  *) echo "Unsupported CUDA release" >&2; exit 1 ;;
esac

printf '%s/bin\n' "$cuda_root" >> "$GITHUB_PATH"
printf 'CUDA_ROOT=%s\n' "$cuda_root" >> "$GITHUB_ENV"
