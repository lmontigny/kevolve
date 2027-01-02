#!/usr/bin/env bash
# Simulation only. No benchmark, kevolve score or hardware history.
set -euo pipefail
case "$1" in
  rtx4090) arch=sm_89 ;;
  b300) arch=sm_103 ;;
  vr200) arch=sm_107 ;;
  *) echo "Unknown simulator profile" >&2; exit 1 ;;
esac
case "$1/$2" in
  rtx4090/cubin|b300/cubin|vr200/cubin) flags=(--cubin) ;;
  vr200/ptx) flags=(--ptx) ;;
  vr200/cubin-O0) flags=(--cubin --ptxas-options=-O0) ;;
  *) echo "Unknown simulation mode" >&2; exit 1 ;;
esac

export VGPU_GPU="nvidia/$1"
export VGPU_DEVICE_COUNT=1
sim="$RUNNER_TEMP/pantheonsim-build"
asset=pantheonsim-0.2.3-linux-x86_64-ubuntu24.04-cuda13.0-5720ea1f13a9c40df947.tar.gz
digest=7cf7ec382a007e4b86f79eebcf9d4e0867466fa8845ac037cb2f8b962a09de58
mkdir "$sim"
curl --fail --silent --show-error --location --retry 3 \
  "https://github.com/pantheongpu/pantheonsim/releases/download/v0.2.3/$asset" \
  -o "$sim/$asset"
printf '%s  %s\n' "$digest" "$sim/$asset" | sha256sum --check
tar -xzf "$sim/$asset" -C "$sim"
"$sim/vgpu" info --gpu "$VGPU_GPU"
nvcc --version

work=$(mktemp -d "$RUNNER_TEMP/rmsnorm.XXXXXXXX")
# Build only the trusted host with the driver API. Candidate code stays device-only.
c++ -std=c++17 -x c++ -I"$CUDA_ROOT/include" src/kevolve/harness/verify.cu \
  -L"$sim" -lcuda -o "$work/verify"
run_checker() (
  cd "$work"
  LD_LIBRARY_PATH="$sim:$sim/shim" timeout 90 ./verify "$@"
)

# A simulator must never produce CUDA event scores.
for flag in --benchmark --benchmark-2048x2048 --benchmark-1024x4095; do
  timing_exit=0
  run_checker 0 "$flag" > "$work/timing-guard.log" 2>&1 || timing_exit=$?
  if [[ $timing_exit != 1 ]] || ! grep -Fxq "Refusing to time a simulated GPU" "$work/timing-guard.log"; then
    cat "$work/timing-guard.log" >&2
    exit 1
  fi
done

# Save ordinary compilation history separately from the simulator results.
# The first proposal is the default block kernel. Test every allowed tuning.
out="$RUNNER_TEMP/rmsnorm-screen"
mkdir "$out"
PYTHONPATH=src python3 -m kevolve optimize kernels/rmsnorm --generator rmsnorm \
  --backend cuda --architecture "$arch" --iterations 32 --history "$out/compile.json"
jq -e '
  .final_population == [] and (.attempts | length) == 33 and
  ([.attempts[].candidate.candidate_id] | unique | length) == 33 and
  all(.attempts[]; .status == "compiled" and .evaluation.score == null)
' "$out/compile.json"
simulate_candidate() {
  local history=$1 index=$2 label=$3
  local source="$out/$label.cu"
  jq -j --argjson i "$index" '.attempts[$i].candidate.source' "$history" > "$source"
  simulate_source "$source" "$label"
}
simulate_source() {
  local source=$1 label=$2
  echo "Simulated $VGPU_GPU / $arch ${flags[*]} $label"
  nvcc --std=c++17 -arch="$arch" "${flags[@]}" "$source" -o "$work/candidate.cubin"
  run_checker 2>&1 | tee "$out/$label.log"
  grep -Fxq "RMSNorm verified" "$out/$label.log"
}
for index in {1..32}; do
  simulate_candidate "$out/compile.json" "$index" "mutation-$index"
done

# The vector template itself counts as one of its 32 configurations.
PYTHONPATH=src python3 -m kevolve optimize kernels/rmsnorm --generator rmsnorm \
  --variant vector --backend cuda --architecture "$arch" --iterations 31 --history "$out/vector.json"
jq -e '
  .final_population == [] and (.attempts | length) == 32 and
  ([.attempts[].candidate.candidate_id] | unique | length) == 32 and
  all(.attempts[]; .status == "compiled" and .evaluation.score == null)
' "$out/vector.json"
for index in {0..31}; do
  simulate_candidate "$out/vector.json" "$index" "vector-$index"
done

# Exercise the new profiling controls on both the 4096 case and the fallback.
PYTHONPATH=src python3 - "$out" <<'PYTHON'
from pathlib import Path
import sys
from kevolve.profiling import controls

variants = controls(Path("."))
for name in ("restrict", "fixed", "fixed_restrict"):
    (Path(sys.argv[1]) / f"{name}.cu").write_text(variants[name])
PYTHON
for name in restrict fixed fixed_restrict; do
  simulate_source "$out/$name.cu" "$name"
done

# cuModuleLoad detects the format from the bytes. Keep the checker's single
# fixed filename even for the explicitly labelled PTX experiment.
echo "Simulated $VGPU_GPU / $arch ${flags[*]} baseline"
nvcc --std=c++17 -arch="$arch" "${flags[@]}" kernels/rmsnorm/candidate.cu -o "$work/candidate.cubin"
run_checker | tee "$work/baseline.log"
grep -Fxq "RMSNorm verified" "$work/baseline.log"

# A driver failure also exits 1. Require the exact signature diagnostic.
expect_rejection() {
  local fixture=$1 expected=$2 diagnostic=$3 result=0
  echo "Simulated $VGPU_GPU / $arch negative control: $fixture"
  nvcc --std=c++17 -arch="$arch" "${flags[@]}" "tests/fixtures/$fixture.cu" -o "$work/candidate.cubin"
  run_checker > "$work/$fixture.log" 2>&1 || result=$?
  cat "$work/$fixture.log"
  if [[ $result != "$expected" ]] || ! grep -Eq "$diagnostic" "$work/$fixture.log"; then
    echo "$fixture: expected exit $expected and $diagnostic, got exit $result" >&2
    exit 1
  fi
}

expect_rejection rmsnorm_noop 2 '^public 1x1 index 0: expected .+, got nan$'
expect_rejection rmsnorm_wrong_size 1 '^Unexpected size for RMSNorm argument 5$'
expect_rejection rmsnorm_extra_arg 1 '^Expected exactly six RMSNorm arguments$'
echo "Simulated baseline passed and all three controls were rejected. No hardware measurement."
