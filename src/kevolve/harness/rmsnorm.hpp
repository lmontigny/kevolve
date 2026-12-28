#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace rmsnorm {

struct Case {
  int rows;
  int width;
  float epsilon;
  float scale;
};

inline constexpr Case cases[] = {
    {1, 1, 1e-5f, 1.f},       {2, 31, 1e-5f, 0.f},
    {3, 32, 1e-6f, 1e-4f},   {5, 257, 1e-5f, 1.f},
    {4, 4096, 1e-5f, 10.f},
};

struct Inputs {
  std::vector<float> x;
  std::vector<float> weight;

  explicit Inputs(Case c) : x(c.rows * c.width), weight(c.width) {
    for (int i = 0; i < c.rows * c.width; ++i)
      x[i] = ((i * 73 + 13) % 251 - 125) * (c.scale / 64.f);
    for (int j = 0; j < c.width; ++j)
      weight[j] = ((j * 17 + 3) % 37 - 18) / 16.f;
  }
};

inline std::vector<double> reference(Case c, const Inputs& inputs) {
  std::vector<double> expected(inputs.x.size());
  for (int row = 0; row < c.rows; ++row) {
    const int start = row * c.width;
    double sum = 0;
    for (int j = 0; j < c.width; ++j) {
      const double x = inputs.x[start + j];
      sum += x * x;
    }
    const double rms = std::sqrt(sum / c.width + c.epsilon);
    for (int j = 0; j < c.width; ++j)
      expected[start + j] = inputs.x[start + j] / rms * inputs.weight[j];
  }
  return expected;
}

inline bool matches(float actual, double expected) {
  return std::isfinite(actual) && std::isfinite(expected) &&
         std::abs(actual - expected) <= 1e-5 + 1e-4 * std::abs(expected);
}

}  // namespace rmsnorm
