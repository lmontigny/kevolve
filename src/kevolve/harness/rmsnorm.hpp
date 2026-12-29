#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rmsnorm {

struct Case {
  int rows;
  int width;
  float epsilon;
  float scale;
  // Zero selects the documented closed-form inputs. Held-out cases use a
  // nonzero seed, so their data cannot be predicted from the source alone.
  std::uint64_t data_seed = 0;
};

inline constexpr Case cases[] = {
    {1, 1, 1e-5f, 1.f},       {2, 31, 1e-5f, 0.f},
    {3, 32, 1e-6f, 1e-4f},   {5, 257, 1e-5f, 1.f},
    {4, 4096, 1e-5f, 10.f},
};

// SplitMix64: a small, portable generator with a stable sequence per seed.
class Random {
 public:
  explicit Random(std::uint64_t seed) : state_(seed) {}

  std::uint64_t next() {
    std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }

  // Uniform in [0, 1) with 24 random bits.
  float unit() { return float(next() >> 40) / 16777216.f; }

  int between(int low, int high) {
    return low + int(next() % std::uint64_t(high - low + 1));
  }

 private:
  std::uint64_t state_;
};

inline constexpr int held_out_count = 4;
inline constexpr std::uint64_t default_held_out_seed = 0x6b65766f6c7665ull;

// Shapes and data that the documented contract does not list. Widths stay
// within the largest public width so the fixed tolerance remains valid.
inline Case held_out_case(std::uint64_t seed, int index) {
  Random random(seed ^ (0xa0761d6478bd642full * std::uint64_t(index + 1)));
  static constexpr int width_limits[held_out_count][2] = {
      {2, 63}, {65, 511}, {513, 2047}, {2049, 4096}};
  static constexpr float epsilons[] = {1e-6f, 1e-5f, 1e-4f};
  Case c{};
  c.rows = random.between(1, 6);
  c.width = random.between(width_limits[index][0], width_limits[index][1]);
  c.epsilon = epsilons[random.next() % 3];
  c.scale = std::pow(10.f, random.unit() * 4.f - 3.f);  // 1e-3 to 1e1
  c.data_seed = random.next() | 1;
  return c;
}

struct Inputs {
  std::vector<float> x;
  std::vector<float> weight;

  explicit Inputs(Case c) : x(c.rows * c.width), weight(c.width) {
    if (c.data_seed != 0) {
      Random random(c.data_seed);
      for (float& value : x) value = (random.unit() * 4.f - 2.f) * c.scale;
      for (float& value : weight) value = random.unit() * 2.25f - 1.125f;
      return;
    }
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
