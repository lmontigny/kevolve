// Export the trusted CPU fixtures to the optional PyTorch comparison worker.
#include <cstdio>
#include "rmsnorm.hpp"

void emit(rmsnorm::Case c) {
  const rmsnorm::Inputs inputs(c);
  const auto expected = rmsnorm::reference(c, inputs);
  std::fwrite(&c.rows, sizeof(int), 1, stdout);
  std::fwrite(&c.width, sizeof(int), 1, stdout);
  std::fwrite(&c.epsilon, sizeof(float), 1, stdout);
  std::fwrite(inputs.x.data(), sizeof(float), inputs.x.size(), stdout);
  std::fwrite(inputs.weight.data(), sizeof(float), inputs.weight.size(), stdout);
  std::fwrite(expected.data(), sizeof(double), expected.size(), stdout);
}

int main() {
  for (auto c : rmsnorm::cases) emit(c);
  for (int i = 0; i < rmsnorm::held_out_count; ++i)
    emit(rmsnorm::held_out_case(rmsnorm::default_held_out_seed, i));
  emit({1024, 4096, 1e-5f, 1.f, 0x726d736e6f726dULL});
  emit({2048, 2048, 1e-5f, 1.f, 0x726d736e6f726dULL});
  emit({1024, 4095, 1e-5f, 1.f, 0x726d736e6f726dULL});
  return std::ferror(stdout) ? 1 : 0;
}
