// Standalone trusted host program. No candidate source or host object is linked.
#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "rmsnorm.hpp"

namespace {

void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* message = nullptr;
  cuGetErrorString(result, &message);
  std::fprintf(stderr, "%s: %s (%d)\n", operation,
               message ? message : "CUDA error", int(result));
  std::exit(1);
}

#define CUDA(call) check((call), #call)

// The driver reads launch argument sizes from the cubin. Check them before
// giving it any pointers into host memory.
void check_signature(CUfunction kernel) {
  const size_t sizes[] = {sizeof(CUdeviceptr), sizeof(CUdeviceptr),
                          sizeof(CUdeviceptr), sizeof(int), sizeof(int),
                          sizeof(float)};
  size_t offset, size;
  for (size_t i = 0; i < 6; ++i) {
    CUDA(cuFuncGetParamInfo(kernel, i, &offset, &size));
    if (size != sizes[i]) {
      std::fprintf(stderr, "Unexpected size for RMSNorm argument %zu\n", i);
      std::exit(1);
    }
  }
  if (cuFuncGetParamInfo(kernel, 6, &offset, &size) != CUDA_ERROR_INVALID_VALUE) {
    std::fprintf(stderr, "Expected exactly six RMSNorm arguments\n");
    std::exit(1);
  }
}

bool parse_seed(const char* text, std::uint64_t* seed) {
  if (text[0] < '0' || text[0] > '9') return false;
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (*end != '\0' || std::strlen(text) > 20) return false;
  *seed = value;
  return true;
}

bool verify(CUfunction kernel, rmsnorm::Case c, const char* label) {
  const rmsnorm::Inputs inputs(c);
  const auto expected = rmsnorm::reference(c, inputs);
  std::vector<float> actual(expected.size(), std::numeric_limits<float>::quiet_NaN());
  const size_t bytes = actual.size() * sizeof(float);
  const size_t weight_bytes = c.width * sizeof(float);
  CUdeviceptr x, weight, output;
  CUDA(cuMemAlloc(&x, bytes));
  CUDA(cuMemAlloc(&weight, weight_bytes));
  CUDA(cuMemAlloc(&output, bytes));
  CUDA(cuMemcpyHtoD(x, inputs.x.data(), bytes));
  CUDA(cuMemcpyHtoD(weight, inputs.weight.data(), weight_bytes));
  CUDA(cuMemcpyHtoD(output, actual.data(), bytes));
  void* args[] = {&x, &weight, &output, &c.rows, &c.width, &c.epsilon};
  CUDA(cuLaunchKernel(kernel, c.rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
  CUDA(cuCtxSynchronize());
  CUDA(cuMemcpyDtoH(actual.data(), output, bytes));
  CUDA(cuMemFree(output));
  CUDA(cuMemFree(weight));
  CUDA(cuMemFree(x));
  for (size_t i = 0; i < actual.size(); ++i) {
    if (!rmsnorm::matches(actual[i], expected[i])) {
      std::fprintf(stderr, "%s %dx%d index %zu: expected %.9g, got %.9g\n",
                   label, c.rows, c.width, i, expected[i], actual[i]);
      return false;
    }
  }
  return true;
}

}  // namespace

// Usage: verify [held-out-seed]. Without a seed, a fixed default is used.
int main(int argc, char** argv) {
  std::uint64_t seed = rmsnorm::default_held_out_seed;
  if (argc > 2 || (argc == 2 && !parse_seed(argv[1], &seed))) {
    std::fprintf(stderr, "Expected at most one decimal held-out seed\n");
    return 1;
  }
  CUDA(cuInit(0));
  CUdevice device;
  CUcontext context;
  CUDA(cuDeviceGet(&device, 0));
  CUDA(cuDevicePrimaryCtxRetain(&context, device));
  CUDA(cuCtxSetCurrent(context));
  CUmodule module;
  CUfunction kernel;
  CUDA(cuModuleLoad(&module, "candidate.cubin"));
  CUDA(cuModuleGetFunction(&kernel, module, "rmsnorm_candidate"));
  check_signature(kernel);
  bool passed = true;
  for (const auto& c : rmsnorm::cases) {
    if (!verify(kernel, c, "public")) {
      passed = false;
      break;
    }
  }
  for (int i = 0; passed && i < rmsnorm::held_out_count; ++i)
    passed = verify(kernel, rmsnorm::held_out_case(seed, i), "held-out");
  CUDA(cuModuleUnload(module));
  CUDA(cuCtxSetCurrent(nullptr));
  CUDA(cuDevicePrimaryCtxRelease(device));
  if (!passed) return 2;
  std::puts("RMSNorm verified");
  return 0;
}
