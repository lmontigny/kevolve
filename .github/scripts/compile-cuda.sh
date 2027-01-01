#!/usr/bin/env bash
# Compile only. Never execute a candidate or link its host code into the checker.
set -euo pipefail

output="$RUNNER_TEMP/cuda-sm_89"
mkdir "$output"
nvcc --version | tee "$output/nvcc.txt"
compile_kernel() {
  local workload=$1 base="$output/$1${2:+-$2}"
  local kernel="$base.cu"
  local variant=()
  if [[ -n ${2:-} ]]; then variant=(--variant "$2"); fi
  PYTHONPATH=src python3 -m kevolve optimize "kernels/$workload" "${variant[@]}" \
    --backend cuda --architecture sm_89 --iterations 0 --history "$base.json" \
    --artifacts "$base.artifacts"
  jq -e '
    .final_population == [] and (.attempts | length) == 1 and
    (.attempts[0].evaluation | .status == "compiled" and .is_mock == false and
      .score == null and .feedback.architecture == "sm_89" and
      .feedback.correctness == "not_run" and .feedback.benchmark == "not_run" and
      .feedback.resources.status == "parsed" and
      (.feedback.resources.kernels[$kernel].registers | type) == "number" and
      .feedback.resources.kernels[$kernel].spill_store_bytes == 0)
  ' --arg kernel "${workload}_candidate" "$base.json"
  local saved
  saved=$(jq -r '.attempts[0].evaluation.feedback.artifacts.ptx' "$base.json")
  grep -Eq "\\.entry[[:space:]]+${workload}_candidate" "$base.artifacts/$saved"
  # Use exactly the device source selected by the CLI, including for variants.
  jq -j '.attempts[0].candidate.source' "$base.json" > "$kernel"
  nvcc --std=c++17 --gpu-architecture=sm_89 --ptx "$kernel" -o "$base.ptx" \
    2>&1 | tee "$base.nvcc.log"
  ptxas --gpu-name=sm_89 --verbose "$base.ptx" -o "$base.cubin" \
    2>&1 | tee "$base.ptxas.log"
  grep -Eq "^[[:space:]]*\\.visible[[:space:]]+\\.entry[[:space:]]+${workload}_candidate" "$base.ptx"
  grep -Eq 'Used [0-9]+ registers?' "$base.ptxas.log"
  test -s "$base.cubin"
}

compile_kernel rmsnorm
compile_kernel rmsnorm block
compile_kernel rmsnorm vector
grep -Fq 'shfl.sync.down' "$output/rmsnorm-block.ptx"
compile_kernel attention

# Compile the trusted host separately. Runtime validation requires a CUDA driver.
nvcc --std=c++17 --gpu-architecture=sm_89 --compile src/kevolve/harness/verify.cu \
  -o "$RUNNER_TEMP/verify.o" 2>&1 | tee "$output/harness.log"
