// The fp16 scale of a Q8_0 block written byte by byte on the GPU (fused_gr_quantize_q8_0): CUDA 12.9 / 13.0's ptxas
// turned __half_as_ushort(__float2half_rn(d)) + two byte stores into F2I.U8.F16 (the scale's value as an integer,
// not its low byte: 0x0cfe written as 0x0c00), upstream Strata d6712de45.  Every block's scale must be the
// round-to-nearest fp16 of amax / 127 and every quant round(v / d).  No model needed: q8_scale_bytes_test
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint16_t bf16_of(float f) { uint32_t x; std::memcpy(&x, &f, 4); return (uint16_t) ((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16); }
static float f32_of_bf16(uint16_t b) { const uint32_t x = (uint32_t) b << 16; float f; std::memcpy(&f, &x, 4); return f; }

int main() {
    const int64_t nb = 4096;
    std::vector<uint16_t> w((size_t) nb * 32);
    uint32_t r = 12345u;
    for (int64_t b = 0; b < nb; ++b) {
        const float mag = std::ldexp(1.0f, (int) (b % 24) - 16);          // block scales from tiny to large
        for (int j = 0; j < 32; ++j) {
            r = r * 1664525u + 1013904223u;
            w[(size_t) (b * 32 + j)] = bf16_of(mag * ((float) (r >> 8) / 16777216.0f * 2.0f - 1.0f));
        }
    }
    uint16_t* dw = nullptr; uint8_t* dq = nullptr;
    if (cudaMalloc(&dw, w.size() * 2) != cudaSuccess || cudaMalloc(&dq, (size_t) nb * 34) != cudaSuccess) { std::puts("no CUDA device"); return 1; }
    cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    strata::kernels::fused_gr_quantize_q8_0(dw, dq, nb, nullptr);
    std::vector<uint8_t> q((size_t) nb * 34);
    if (cudaDeviceSynchronize() != cudaSuccess || cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::puts("the kernel failed"); return 1;
    }
    int64_t bad_scale = 0, bad_quant = 0;
    for (int64_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(f32_of_bf16(w[(size_t) (b * 32 + j)])));
        const float d = amax / 127.0f;
        const uint16_t want = strata::kernels::f16_from_f32(d), got = (uint16_t) (q[(size_t) b * 34] | (q[(size_t) b * 34 + 1] << 8));
        if (want != got) { if (bad_scale++ < 3) std::printf("  block %lld: scale %04x, want %04x\n", (long long) b, got, want); }
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int want_q = (int) std::lrintf(std::roundf(f32_of_bf16(w[(size_t) (b * 32 + j)]) * id));
            if ((int) (int8_t) q[(size_t) b * 34 + 2 + j] != want_q && std::abs((int) (int8_t) q[(size_t) b * 34 + 2 + j] - want_q) > 1) ++bad_quant;
        }
    }
    std::printf("Q8_0 scale bytes: %lld of %lld scales wrong, %lld quants off by more than 1\n", (long long) bad_scale, (long long) nb,
                (long long) bad_quant);
    return bad_scale == 0 && bad_quant == 0 ? 0 : 1;
}
