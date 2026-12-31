# RMSNorm in Triton and Helion

<a id="delivery-order-and-acceptance-checks"></a>

See [PLAN.md](../PLAN.md#python-kernel-dsls) for the delivery order and
acceptance checks. These examples illustrate two Python frontends.
Neither is available in the kevolve CLI.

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
- The CUDA checker expects a six-argument symbol and 256 threads per block.
  A JIT kernel may use another ABI or launch geometry. A trusted launch
  adapter must preserve the same fixtures, reference and timing protocol.
  Keep invalid, duplicate, compile-only and simulated attempts out of
  hardware rankings.
