// GPTQ calibration: H += X^T X for bf16 activations X [rows][K] (hipBLASLt, fp32 accumulate, fp32 H).
#include <hipblaslt/hipblaslt.h>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

#include "behemoth/gpu.hpp"
#include "behemoth/qwen_hess.hpp"

namespace behemoth {
namespace {
void chk(hipblasStatus_t s, const char *w) {
    if (s != HIPBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(w) + ": hipBLASLt status " + std::to_string(int(s)));
}
struct Plan {
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t a{}, c{};
    hipblasLtMatmulAlgo_t algo{};
    size_t ws = 0;
};
}  // namespace
struct HessGemm::Impl {
    hipblasLtHandle_t h{};
    std::map<std::tuple<int, int, int>, Plan> plans;
    void *workspace = nullptr;
    size_t wsize = 64u << 20;
};
HessGemm::HessGemm() : p_(new Impl) {
    chk(hipblasLtCreate(&p_->h), "create");
    HIP_CHECK(hipMalloc(&p_->workspace, p_->wsize));
}
HessGemm::~HessGemm() {
    if (p_->workspace) (void)hipFree(p_->workspace);
    hipblasLtDestroy(p_->h);
    delete p_;
}
// H[K][K] (row-major = col-major, symmetric) += X^T X; X row-major [rows][K], leading dim ldx
void HessGemm::acc(const uint16_t *x, int ldx, int rows, int K, float *H, hipStream_t st) {
    auto key = std::make_tuple(K, rows, ldx);
    auto it = p_->plans.find(key);
    if (it == p_->plans.end()) {
        Plan p;
        chk(hipblasLtMatmulDescCreate(&p.op, HIPBLAS_COMPUTE_32F, HIP_R_32F), "desc");
        hipblasOperation_t none = HIPBLAS_OP_N, tr = HIPBLAS_OP_T;
        chk(hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSA, &none, sizeof none), "transa");
        chk(hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSB, &tr, sizeof tr), "transb");
        // col-major view: A = B = X^T as a K x rows matrix with ld ldx; D = A * B^T = X^T X (K x K)
        chk(hipblasLtMatrixLayoutCreate(&p.a, HIP_R_16BF, uint64_t(K), uint64_t(rows), ldx), "layout a");
        chk(hipblasLtMatrixLayoutCreate(&p.c, HIP_R_32F, uint64_t(K), uint64_t(K), K), "layout c");
        hipblasLtMatmulPreference_t pref{};
        chk(hipblasLtMatmulPreferenceCreate(&pref), "pref");
        size_t wsz = p_->wsize;
        chk(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof wsz), "prefws");
        hipblasLtMatmulHeuristicResult_t r[1];
        int n = 0;
        chk(hipblasLtMatmulAlgoGetHeuristic(p_->h, p.op, p.a, p.a, p.c, p.c, pref, 1, r, &n), "heuristic");
        hipblasLtMatmulPreferenceDestroy(pref);
        if (n < 1) throw std::runtime_error("HessGemm: no hipBLASLt algorithm");
        p.algo = r[0].algo;
        p.ws = r[0].workspaceSize;
        it = p_->plans.emplace(key, p).first;
    }
    const float one = 1.f;
    chk(hipblasLtMatmul(p_->h, it->second.op, &one, x, it->second.a, x, it->second.a, &one, H, it->second.c, H, it->second.c,
                        &it->second.algo, p_->workspace, it->second.ws, st),
        "matmul");
}
}  // namespace behemoth
