// Multimodal (M-RoPE) rope positions of the Qwen4 text path. Text-only sequences use position = cache index (map not
// set). A sequence with images has a per-slot table of the 3 rope positions (t, h, w) of every prompt token (image
// tokens: t = start, h = start + row, w = start + col; text tokens: one running value) and a delta for the tokens after
// the prompt (position = cache index + delta). The rope frequency j (0..31 of the 64 rotary dims) takes the position of
// axis j % 3 (mrope_interleaved, sections [11, 11, 10]). Kernels pass the map by value; tab == nullptr = identity.
#pragma once
#include <hip/hip_runtime.h>

struct QRopeMap {
    const int *tab = nullptr;    // [slots][rmax][3]
    const int *len = nullptr;    // [slots] valid rows of the table (the mm prompt length), 0 = none
    const int *delta = nullptr;  // [slots]
    int rmax = 0;
};

#ifdef __HIPCC__
__device__ __forceinline__ float qrope_pos(const QRopeMap &m, int slot, int p, int sel) {
    if (!m.tab) return float(p);
    if (p < m.len[slot]) return float(m.tab[(long(slot) * m.rmax + p) * 3 + sel]);
    return float(p + m.delta[slot]);
}
#endif
