// Hardware ceilings for docs/THEORY.md: device copy bandwidth, a read-only stream (what a GEMV sees), host<->device
// copies (pinned), peer copies, and the SM / memory clocks under a sustained load at the power cap.
//   build/bench_hw [device=0]
#include <cuda_runtime.h>
#include <nvml.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void read_sum(const int4* __restrict__ p, size_t n, int* out) {
  int acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int4 v = __ldg(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x7fffffff) *out = acc;  // never true in practice: keeps the loads alive
}

static float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

template <class F> static float time_ms(F f, int reps = 11) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  std::vector<float> t;
  f();  // warm
  for (int r = 0; r < reps; ++r) {
    CK(cudaEventRecord(a)); f(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms);
  }
  return median(t);
}

int main(int argc, char** argv) {
  int dev = argc > 1 ? atoi(argv[1]) : 0;
  CK(cudaSetDevice(dev));
  cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, dev));
  const size_t bytes = 4ull << 30;  // 4 GiB: far beyond L2
  char *a, *b; int* o;
  CK(cudaMalloc(&a, bytes)); CK(cudaMalloc(&b, bytes)); CK(cudaMalloc(&o, 4));
  CK(cudaMemset(a, 1, bytes)); CK(cudaMemset(b, 2, bytes));
  printf("device %d: %s, %d SMs\n", dev, pr.name, pr.multiProcessorCount);

  float ms = time_ms([&] { CK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice)); });
  printf("D2D copy        %7.1f GB/s (read + write)\n", 2.0 * bytes / ms / 1e6);
  for (int bpsm : {2, 4, 8}) {
    int grid = pr.multiProcessorCount * bpsm;
    ms = time_ms([&] { read_sum<<<grid, 1024>>>((const int4*)a, bytes / 16, o); });
    printf("read stream     %7.1f GB/s (%d blocks/SM x 1024)\n", bytes / ms / 1e6, bpsm);
  }

  const size_t hb = 1ull << 30;
  void* h; CK(cudaMallocHost(&h, hb));
  ms = time_ms([&] { CK(cudaMemcpy(a, h, hb, cudaMemcpyHostToDevice)); }, 5);
  printf("H2D pinned      %7.1f GB/s\n", hb / ms / 1e6);
  ms = time_ms([&] { CK(cudaMemcpy(h, a, hb, cudaMemcpyDeviceToHost)); }, 5);
  printf("D2H pinned      %7.1f GB/s\n", hb / ms / 1e6);

  int n; CK(cudaGetDeviceCount(&n));
  int peer = dev == 0 ? 1 : 0, can = 0;
  if (n > 1) CK(cudaDeviceCanAccessPeer(&can, dev, peer));
  if (can) {
    cudaDeviceEnablePeerAccess(peer, 0); cudaGetLastError();
    char* p; CK(cudaSetDevice(peer)); CK(cudaMalloc(&p, hb)); CK(cudaSetDevice(dev));
    ms = time_ms([&] { CK(cudaMemcpyPeer(p, peer, a, dev, hb)); }, 5);
    printf("peer copy %d->%d %7.1f GB/s\n", dev, peer, hb / ms / 1e6);
    // small-message latency: what an all-reduce of one decode row pays
    ms = time_ms([&] { for (int i = 0; i < 1000; ++i) CK(cudaMemcpyPeerAsync(p, peer, a, dev, 9216)); }, 5);
    printf("peer 9 KiB x1000 %6.2f us each\n", ms);
    CK(cudaSetDevice(peer)); CK(cudaFree(p)); CK(cudaSetDevice(dev));
  } else {
    printf("peer copy       n/a\n");
  }

  // clocks under a sustained read load (~10 s)
  nvmlInit(); nvmlDevice_t nd; nvmlDeviceGetHandleByIndex(dev, &nd);
  int grid = pr.multiProcessorCount * 4;
  unsigned smin = 1u << 30, smax = 0, mclk = 0, pw = 0;
  for (int k = 0; k < 40; ++k) {
    for (int i = 0; i < 20; ++i) read_sum<<<grid, 1024>>>((const int4*)a, bytes / 16, o);
    unsigned s, m, p;
    nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &s); nvmlDeviceGetClockInfo(nd, NVML_CLOCK_MEM, &m);
    nvmlDeviceGetPowerUsage(nd, &p);
    smin = std::min(smin, s); smax = std::max(smax, s); mclk = m; pw = std::max(pw, p);
    CK(cudaDeviceSynchronize());
  }
  printf("under read load: SM %u-%u MHz, mem %u MHz, peak %.0f W\n", smin, smax, mclk, pw / 1000.0);
  nvmlShutdown();
  return 0;
}
