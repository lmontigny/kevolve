// Standalone trusted host program. No candidate source or host object is linked.
#include <cuda.h>

#include <array>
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

// Only the trusted host chooses a timed case. The data seed is independent
// of candidate source and of the held-out correctness seed.
constexpr rmsnorm::Case timing_cases[] = {
    {1024, 4096, 1e-5f, 1.f, 0x726d736e6f726dULL},
    {2048, 2048, 1e-5f, 1.f, 0x726d736e6f726dULL},
    {1024, 4095, 1e-5f, 1.f, 0x726d736e6f726dULL},
};

const rmsnorm::Case* benchmark_case(const char* flag) {
  if (std::strcmp(flag, "--benchmark") == 0) return &timing_cases[0];
  if (std::strcmp(flag, "--benchmark-2048x2048") == 0) return &timing_cases[1];
  if (std::strcmp(flag, "--benchmark-1024x4095") == 0) return &timing_cases[2];
  return nullptr;
}

constexpr int launches = 10;
struct Timing {
  int warmups = 0;
  float warmup_ms = 0;
  std::array<float, 11> samples{};
};

bool verify(CUfunction kernel, rmsnorm::Case c, const char* label,
            Timing* timing = nullptr) {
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
  const auto launch = [&]() {
    CUDA(cuLaunchKernel(kernel, c.rows, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
  };
  const auto matches_reference = [&]() {
    CUDA(cuMemcpyDtoH(actual.data(), output, bytes));
    for (size_t i = 0; i < actual.size(); ++i) {
      if (!rmsnorm::matches(actual[i], expected[i])) {
        std::fprintf(stderr, "%s %dx%d index %zu: expected %.9g, got %.9g\n",
                     label, c.rows, c.width, i, expected[i], actual[i]);
        return false;
      }
    }
    return true;
  };

  launch();
  CUDA(cuCtxSynchronize());
  bool passed = matches_reference();
  if (passed && timing) {
    CUevent start, stop;
    CUDA(cuEventCreate(&start, CU_EVENT_DEFAULT));
    CUDA(cuEventCreate(&stop, CU_EVENT_DEFAULT));
    // A handful of launches can finish before a cold GPU ramps up.
    CUDA(cuEventRecord(start, nullptr));
    do {
      for (int i = 0; i < launches; ++i) launch();
      timing->warmups += launches;
      CUDA(cuEventRecord(stop, nullptr));
      CUDA(cuEventSynchronize(stop));
      CUDA(cuEventElapsedTime(&timing->warmup_ms, start, stop));
    } while (timing->warmup_ms < 500.f && timing->warmups < 100000);
    for (float& sample : timing->samples) {
      // Reset to quiet NaN outside the timed interval.
      CUDA(cuMemsetD32(output, 0x7fc00000u, actual.size()));
      CUDA(cuEventRecord(start, nullptr));
      for (int i = 0; i < launches; ++i) launch();
      CUDA(cuEventRecord(stop, nullptr));
      CUDA(cuEventSynchronize(stop));
      CUDA(cuEventElapsedTime(&sample, start, stop));
      sample /= launches;
    }
    CUDA(cuEventDestroy(stop));
    CUDA(cuEventDestroy(start));
    passed = matches_reference();
  }
  CUDA(cuMemFree(output));
  CUDA(cuMemFree(weight));
  CUDA(cuMemFree(x));
  return passed;
}

}  // namespace

int main(int argc, char** argv) {
  std::uint64_t seed = rmsnorm::default_held_out_seed;
  const auto* benchmark = argc == 3 ? benchmark_case(argv[2]) : nullptr;
  if ((argc > 2 && !benchmark) || (argc >= 2 && !parse_seed(argv[1], &seed))) {
    std::fprintf(stderr, "Usage: verify [held-out-seed [--benchmark|--benchmark-2048x2048|--benchmark-1024x4095]]\n");
    return 1;
  }
  if (benchmark && std::getenv("VGPU_GPU")) {
    std::fprintf(stderr, "Refusing to time a simulated GPU\n");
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
  Timing timing;
  char gpu[256]{};
  int major = 0, minor = 0, driver = 0;
  if (passed && benchmark) {
    CUDA(cuDeviceGetName(gpu, sizeof(gpu), device));
    CUDA(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
    CUDA(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
    CUDA(cuDriverGetVersion(&driver));
    passed = verify(kernel, *benchmark, "benchmark", &timing);
  }
  CUDA(cuModuleUnload(module));
  CUDA(cuCtxSetCurrent(nullptr));
  CUDA(cuDevicePrimaryCtxRelease(device));
  if (!passed) return 2;
  std::puts("RMSNorm verified");
  if (benchmark) {
    std::printf("%s\n", gpu);
    std::printf("{\"rows\":%d,\"width\":%d,\"warmups\":%d,\"warmup_ms\":%.9g,"
                "\"launches_per_sample\":%d,"
                "\"architecture\":\"sm_%d%d\",\"driver_api\":%d,\"cuda_headers\":%d,"
                "\"samples_ms\":[",
                benchmark->rows, benchmark->width, timing.warmups, timing.warmup_ms,
                launches, major, minor,
                driver, CUDA_VERSION);
    for (size_t i = 0; i < timing.samples.size(); ++i)
      std::printf("%s%.9g", i ? "," : "", timing.samples[i]);
    std::puts("]}");
  }
  return 0;
}
