# Attention workload scaffold

`candidate.cu` is a deliberately serial, correctness-oriented dense attention
baseline. It maps query heads to KV heads as follows:

- MHA: `num_query_heads == num_kv_heads`
- GQA: `1 < num_kv_heads < num_query_heads`
- MQA: `num_kv_heads == 1`

The kernel supports causal and non-causal attention and distinct query/KV
sequence lengths. It does not implement a KV cache manager, paged attention,
backpropagation, dropout, or fused projections.

The [attention harness](harness/) is still a placeholder. Mutation is
restricted to `candidate.cu`. No GPU performance result has been measured
for this scaffold. See [PLAN.md](../../PLAN.md#from-rmsnorm-to-autonomous-search)
for workload priorities.
