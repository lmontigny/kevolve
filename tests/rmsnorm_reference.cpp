#include "rmsnorm.hpp"

#include <cassert>
#include <cmath>
#include <limits>
#include <set>
#include <tuple>

namespace {

// Single-precision row loop, as in kernels/rmsnorm/candidate.cu.
std::vector<float> serial_float(rmsnorm::Case c, const rmsnorm::Inputs& in) {
  std::vector<float> y(in.x.size());
  for (int row = 0; row < c.rows; ++row) {
    float sum = 0.f;
    for (int j = 0; j < c.width; ++j)
      sum += in.x[row * c.width + j] * in.x[row * c.width + j];
    const float inverse = 1.f / std::sqrt(sum / c.width + c.epsilon);
    for (int j = 0; j < c.width; ++j)
      y[row * c.width + j] = in.x[row * c.width + j] * inverse * in.weight[j];
  }
  return y;
}

bool all_match(const std::vector<float>& y, const std::vector<double>& expected) {
  for (size_t i = 0; i < y.size(); ++i)
    if (!rmsnorm::matches(y[i], expected[i])) return false;
  return true;
}

void check_held_out() {
  using rmsnorm::held_out_case;
  auto key = [](rmsnorm::Case c) {
    return std::make_tuple(c.rows, c.width, c.epsilon, c.scale, c.data_seed);
  };
  // Stable per seed and index, different across seeds.
  assert(key(held_out_case(7, 2)) == key(held_out_case(7, 2)));
  std::set<int> widths;
  for (std::uint64_t seed = 0; seed < 64; ++seed)
    widths.insert(held_out_case(seed, 3).width);
  assert(widths.size() > 32);
  const rmsnorm::Inputs a(held_out_case(1, 0)), b(held_out_case(2, 0));
  assert(a.x != b.x);

  for (std::uint64_t seed = 0; seed < 300; ++seed) {
    for (int i = 0; i < rmsnorm::held_out_count; ++i) {
      const rmsnorm::Case c = held_out_case(seed, i);
      assert(c.data_seed != 0 && c.rows >= 1 && c.rows <= 6);
      assert(c.width >= 2 && c.width <= 4096);
      assert(c.scale >= 1e-3f && c.scale <= 1e1f);
      const rmsnorm::Inputs inputs(c);
      const auto expected = rmsnorm::reference(c, inputs);
      // A correct single-precision kernel must not be rejected.
      assert(all_match(serial_float(c, inputs), expected));
      // A kernel that ignores epsilon or the weight must be rejected.
      rmsnorm::Case no_eps = c;
      no_eps.epsilon = 0.f;
      if (c.scale < 1e-2f) assert(!all_match(serial_float(no_eps, inputs), expected));
      rmsnorm::Inputs unweighted = inputs;
      for (float& w : unweighted.weight) w = 1.f;
      assert(!all_match(serial_float(c, unweighted), expected));
    }
  }
}

}  // namespace

int main() {
  // The two rows have different denominators, 3 and sqrt(5).
  rmsnorm::Case c{2, 2, 1.f, 1.f};
  rmsnorm::Inputs inputs(c);
  inputs.x = {4.f, 0.f, -2.f, 2.f};
  inputs.weight = {1.5f, -0.5f};
  const auto y = rmsnorm::reference(c, inputs);
  assert(y[0] == 2.0 && y[1] == 0.0);
  assert(std::abs(y[2] + 3 / std::sqrt(5.0)) < 1e-12);
  assert(std::abs(y[3] + 1 / std::sqrt(5.0)) < 1e-12);

  assert(rmsnorm::matches(0.000009f, 0.0));
  assert(!rmsnorm::matches(0.00002f, 0.0));
  assert(rmsnorm::matches(-10.0009f, -10.0));
  assert(!rmsnorm::matches(-10.002f, -10.0));
  assert(!rmsnorm::matches(std::numeric_limits<float>::quiet_NaN(), 0));
  assert(!rmsnorm::matches(std::numeric_limits<float>::infinity(), 0));
  for (const auto& test : rmsnorm::cases) {
    const rmsnorm::Inputs data(test);
    const auto expected = rmsnorm::reference(test, data);
    for (double value : expected) {
      assert(rmsnorm::matches(static_cast<float>(value), value));
      if (test.scale == 0) assert(value == 0);
    }
  }
  check_held_out();
}
