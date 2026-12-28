#include "rmsnorm.hpp"

#include <cassert>
#include <limits>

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
}
