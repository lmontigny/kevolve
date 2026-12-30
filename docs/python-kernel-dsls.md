# Python kernel frontends for kevolve

**Proposed experiment for later.** Start with a hand-written Triton RMSNorm,
then express the same operation in Helion targeting Triton. Keep CUDA C++
as the measured reference. The current CLI supports mock and CUDA evaluation.
No new runtime dependencies are needed for this plan.

## What changes at each level?

For each row, calculate the sum of squares in FP32, divide by the true width,
add epsilon and multiply the normalized inputs by the weights. The first
experiment uses contiguous FP32 tensors throughout.

| Source | Example search decision | What to inspect |
| --- | --- | --- |
| CUDA C++ | Change the order of per-thread additions or warp shuffles | PTX, registers and spills |
| Triton | Keep a row in one program or stream column tiles and reread it | Tile size, warps, masks, reduction lowering |
| Helion | Express a row reduction or fused residual normalization with tensor operations on tiles | Selected config, emitted Triton, number of launches |

For width 257, a Triton program could load a padded tile of 512 elements,
mask columns 257–511, reduce with `tl.sum` and divide by **257**. A streaming
alternative could accumulate smaller tiles, then reread for the output.
The [Triton normalization tutorial](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)
illustrates this programming model. RMSNorm skips mean subtraction.

With Helion, the corresponding experiment tiles rows with `hl.tile` and
writes the reduction with PyTorch tensor operations. Start with one explicit
configuration and the Triton lowering. The [Helion tutorials](https://helionlang.com/helion_tutorials.html)
and [backend settings](https://helionlang.com/api/settings.html) describe these controls.
Inspect the emitted Triton to see which choices the compiler actually made.

For example, these **untested sketches** show the same forward operation.
The host provides the output buffer. The Triton launch uses one program per
row and a tile large enough to hold the padded width.

```python
@triton.jit
def rms_triton(x, w, out, width, eps, TILE: tl.constexpr):
    col = tl.arange(0, TILE)
    offsets = tl.program_id(0) * width + col
    valid = col < width
    values = tl.load(x + offsets, mask=valid, other=0.0)
    scale = tl.rsqrt(tl.sum(values * values, axis=0) / width + eps)
    weights = tl.load(w + col, mask=valid, other=0.0)
    tl.store(out + offsets, values * scale * weights, mask=valid)

@helion.kernel(autotune_effort="none")
def rms_helion(x, w, out, eps):
    for rows in hl.tile(x.size(0)):
        values = x[rows, :]
        scale = torch.rsqrt(values.square().mean(dim=1, keepdim=True) + eps)
        out[rows, :] = values * scale * w[:]
```

In the [Helion RMSNorm example](https://helionlang.com/examples/rms_norm.html)
the forward path also saves intermediate values for the backward pass.
Use only the normalized output for parity with kevolve's inference kernel.

## How this fits the repository

- Keep `EvolutionEngine`, `Population` and JSON history independent of the
  language. Bind one generator and evaluator per run. Separate the source
  frontend from the execution target, so Triton on NVIDIA and a future AMD
  target can use different toolchains.
- Store reviewed templates under `kernels/rmsnorm/`. Include the frontend,
  template revision and explicit schedule in candidate identity, even when
  two launch configurations share identical Python text. Preserve existing
  CUDA IDs. Record compiler, target, emitted code digest and cache state.
- Start with a typed edit such as a reduction tree, or a schedule such as
  a row tile with four warps. Validate and render it in trusted code.
  Never import or execute arbitrary model-authored Python. Compile in an
  isolated worker with no secrets, bounded resources and no network access.
- Keep GPU dependencies in optional worker images. On a Mac test the
  renderers, shape rules, rejected edits, identity and history using mock
  evaluation. Only a physical GPU can supply a hardware score.

## Delivery order and acceptance checks

1. **Triton correctness.** Add a reviewed one-program-per-row kernel and
   an opt-in evaluator. The current checker expects a six-argument CUDA
   symbol and 256 threads per block. A JIT kernel may use another ABI or
   launch geometry. Extract shared cases and reference calculations from
   the trusted C++ harness into a fixture provider. Test parity with CUDA
   before accepting a new trusted launch adapter. Run all public and
   held-out cases, NaN prefill, tail checks and a no-op negative control.
   Keep the score empty until timing parity is established.
2. **Triton search on H100.** Start with fixed launch settings, then compare
   row and streaming variants under the same proposal budget. Use one
   trusted CUDA-event protocol and stream, preallocated buffers, identical
   inputs, precision, warm-up, sample counts and a fresh winner repeat.
   Run the CUDA baseline through the same timing path to check overhead.
   Exclude JIT from steady-state latency and report cold compilation separately.
   Count every configuration tried by [Triton autotuning](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
   or disable it during the comparison.
3. **Helion parity.** Reuse the trusted fixture and timing path. Supply a
   fixed [Helion configuration](https://helionlang.com/api/config.html)
   and disable inner search. Record generated code and reject fallback or
   unexpected multi-kernel paths from the single-kernel comparison. Then
   compare Helion's own tuner with kevolve under equal measurement budgets.
4. **Fusion experiment.** Try residual addition plus RMSNorm. Define a new
   workload with explicit outputs, including whether the residual must be
   returned. Time the entire operation for every implementation. Keep it
   separate from the single-kernel RMSNorm ranking.

A useful result can be a tie. If Helion emits essentially the same Triton
kernel as the hand-written version, report that finding and the difference
in compilation cost. Keep invalid, duplicate, compile-only and simulated
attempts out of hardware rankings.
