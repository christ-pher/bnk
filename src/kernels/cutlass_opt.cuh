// Selective opt-in for NVIDIA ptxas sm_70 StageAndFence pass.
//
// In CUDA 12.8 ptxas for Volta (sm_70), pass 0x1b (StageAndFence) checks
// strstr(mangled_entry_name, "cutlass"). Applying it globally hurts far more
// hand-tuned kernels than it helps (spill regressions + 4-5x slower ptxas), so
// we opt in strictly per-kernel / per-instantiation where interleaved V100 A/B
// benchmarks confirm a repeatable, bit-exact speedup.
//
// Usage:
//   - Non-template kernel: wrap the __global__ definition in
//       namespace cutlass_opt { __global__ void foo_k(...) { ... } }
//       using cutlass_opt::foo_k;
//   - Specific template instantiation(s): add
//       `typename CutlassTag = cutlass_tag_t<cond>`
//     to the kernel template parameter list (or `= cutlass_tag` for all
//     instantiations). Launch sites and cudaFuncSetAttribute stay unchanged.
#pragma once

#include <type_traits>

namespace bnk {

struct cutlass_tag {};

template <bool Enable>
using cutlass_tag_t = std::conditional_t<Enable, cutlass_tag, void>;

}  // namespace bnk
