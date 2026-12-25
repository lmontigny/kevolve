// Correctness-oriented dense attention baseline for MHA, GQA, and MQA.
// Layout: Q [B, Hq, Sq, D], K/V [B, Hkv, Skv, D], O [B, Hq, Sq, D].
// Launch: grid=(query_length, num_query_heads, batch_size), block=(1, 1, 1).
extern "C" __global__ void attention_candidate(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    int batch_size,
    int num_query_heads,
    int num_kv_heads,
    int query_length,
    int kv_length,
    int head_dim,
    int query_position_offset,
    bool causal) {
  if (threadIdx.x != 0) return;

  const int query_index = blockIdx.x;
  const int query_head = blockIdx.y;
  const int batch = blockIdx.z;
  if (batch >= batch_size || query_head >= num_query_heads ||
      query_index >= query_length || num_kv_heads <= 0 ||
      num_query_heads % num_kv_heads != 0 || kv_length <= 0 || head_dim <= 0) {
    return;
  }

  const int queries_per_kv_head = num_query_heads / num_kv_heads;
  const int kv_head = query_head / queries_per_kv_head;
  const long long q_base =
      ((long long)batch * num_query_heads * query_length +
       (long long)query_head * query_length + query_index) * head_dim;
  const int causal_limit = query_position_offset + query_index;
  const float scale = rsqrtf((float)head_dim);

  float maximum = -3.402823466e+38F;
  for (int kv_index = 0; kv_index < kv_length; ++kv_index) {
    if (causal && kv_index > causal_limit) break;
    const long long k_base =
        ((long long)batch * num_kv_heads * kv_length +
         (long long)kv_head * kv_length + kv_index) * head_dim;
    float score = 0.0f;
    for (int column = 0; column < head_dim; ++column) {
      score += query[q_base + column] * key[k_base + column];
    }
    maximum = fmaxf(maximum, score * scale);
  }

  float denominator = 0.0f;
  for (int kv_index = 0; kv_index < kv_length; ++kv_index) {
    if (causal && kv_index > causal_limit) break;
    const long long k_base =
        ((long long)batch * num_kv_heads * kv_length +
         (long long)kv_head * kv_length + kv_index) * head_dim;
    float score = 0.0f;
    for (int column = 0; column < head_dim; ++column) {
      score += query[q_base + column] * key[k_base + column];
    }
    denominator += expf(score * scale - maximum);
  }

  for (int column = 0; column < head_dim; ++column) {
    float accumulator = 0.0f;
    for (int kv_index = 0; kv_index < kv_length; ++kv_index) {
      if (causal && kv_index > causal_limit) break;
      const long long k_base =
          ((long long)batch * num_kv_heads * kv_length +
           (long long)kv_head * kv_length + kv_index) * head_dim;
      const long long v_base = k_base;
      float score = 0.0f;
      for (int inner = 0; inner < head_dim; ++inner) {
        score += query[q_base + inner] * key[k_base + inner];
      }
      const float probability = expf(score * scale - maximum) / denominator;
      accumulator += probability * value[v_base + column];
    }
    output[q_base + column] = accumulator;
  }
}
