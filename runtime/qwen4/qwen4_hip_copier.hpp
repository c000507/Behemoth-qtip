#pragma once
// HIP implementation of the staging Copier: pinned (hipHostMalloc) slots, hipMemcpyAsync on the caller's stream, events.
// Header-only; include only from HIP builds.
#include <hip/hip_runtime.h>

#include <stdexcept>

#include "qwen4_ngram.hpp"

namespace behemoth::q4 {
struct HipCopier : Copier {
    static void ck(hipError_t e, const char *what) {
        if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
    }
    uint8_t *alloc_pinned(size_t bytes) override {
        void *p = nullptr;
        ck(hipHostMalloc(&p, bytes, hipHostMallocDefault), "hipHostMalloc");
        return static_cast<uint8_t *>(p);
    }
    void free_pinned(uint8_t *p) override { (void)hipHostFree(p); }
    void h2d_async(void *dst, const void *src, size_t bytes, void *stream) override {
        ck(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, static_cast<hipStream_t>(stream)), "hipMemcpyAsync");
    }
    void *event_record(void *stream) override {
        hipEvent_t ev;
        ck(hipEventCreateWithFlags(&ev, hipEventDisableTiming), "hipEventCreate");
        ck(hipEventRecord(ev, static_cast<hipStream_t>(stream)), "hipEventRecord");
        return ev;
    }
    bool event_done(void *ev) override { return hipEventQuery(static_cast<hipEvent_t>(ev)) == hipSuccess; }
    void event_free(void *ev) override { (void)hipEventDestroy(static_cast<hipEvent_t>(ev)); }
};
}  // namespace behemoth::q4
