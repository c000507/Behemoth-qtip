#pragma once
// GPTQ calibration helper: H += X^T X on the GPU (hipBLASLt, bf16 inputs, fp32 accumulation)
#include <hip/hip_runtime.h>
#include <cstdint>

namespace behemoth {
class HessGemm {
    struct Impl;
    Impl *p_;

  public:
    HessGemm();
    ~HessGemm();
    HessGemm(const HessGemm &) = delete;
    HessGemm &operator=(const HessGemm &) = delete;
    void acc(const uint16_t *x, int ldx, int rows, int K, float *H, hipStream_t st);
};
}  // namespace behemoth
