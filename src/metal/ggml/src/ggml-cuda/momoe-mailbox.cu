// Momoe: the mailbox ops (include/ggml-momoe-mailbox.h) on CUDA.
#include "common.cuh"
#include "momoe-mailbox.cuh"

#include "ggml-impl.h"
#include "ggml-momoe-mailbox.h"

#define MOMOE_MB_BLOCK 256

// store the payload into host memory, make it visible to the host, then raise the flag: a host that sees the flag sees
// the payload
static __global__ void momoe_mb_send(const float * __restrict__ x, const int32_t * __restrict__ ids, float * mb_f32,
        int32_t * mb_i32, volatile uint32_t * flag, const volatile uint32_t * epoch, const int n_f32, const int n_i32) {
    for (int i = threadIdx.x; i < n_f32; i += blockDim.x) {
        mb_f32[i] = x[i];
    }
    for (int i = threadIdx.x; i < n_i32; i += blockDim.x) {
        mb_i32[i] = ids[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *flag = *epoch;
        __threadfence_system();
    }
}

// one block: thread 0 waits for the host's flag (the host stored the payload before it), then the block copies it
// (32-bit words: an F32 or an I32 output, the CPU's floats or its slot numbers)
static __global__ void momoe_mb_wait(const volatile uint32_t * mb_f32, uint32_t * __restrict__ dst, volatile uint32_t * flag,
        const volatile uint32_t * epoch, volatile uint32_t * timeout, const int n) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const uint32_t want = *epoch;
        const long long t0 = clock64();
        ok = 1;
        while (*flag != want) {
            __nanosleep(200);
            if (clock64() - t0 > 40000000000LL) {          // ~20 s at 2 GHz: the CPU never answered
                *timeout = 1;
                ok = 0;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = ok ? mb_f32[i] : 0u;
    }
}

// WAIT with a slot mask (dev_i32, n_i32 slots of n_f32 / n_i32 words): a block a slot; each waits for the flag, then
// copies its slot in 16-byte loads where the host marked it (the CPU computed that expert) and writes zeros where it did
// not.  One block reading every slot 4 bytes a thread over PCIe took ~50-120 us a layer (Gemma 4: 90 KB a layer, of
// which ~1 slot in 8 is the CPU's), and the host zeroed the rest first
static __global__ void momoe_mb_wait_slots(const float4 * mb, const volatile int32_t * mask, float4 * __restrict__ dst,
        volatile uint32_t * flag, const volatile uint32_t * epoch, volatile uint32_t * timeout, const int slot4) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const uint32_t want = *epoch;
        const long long t0 = clock64();
        ok = 1;
        while (*flag != want) {
            __nanosleep(200);
            if (clock64() - t0 > 40000000000LL || *timeout) {
                *timeout = 1;
                ok = 0;
                break;
            }
        }
        __threadfence_system();
        ok = ok && mask[blockIdx.x] != 0;
    }
    __syncthreads();
    float4 * d = dst + (size_t) blockIdx.x * slot4;
    const float4 * src = mb + (size_t) blockIdx.x * slot4;
    for (int i = threadIdx.x; i < slot4; i += blockDim.x) {
        d[i] = ok ? __ldcv(src + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

static const momoe_mailbox_op * momoe_mailbox_of(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return nullptr;
    }
    const ggml_custom_op_params * p = (const ggml_custom_op_params *) op->op_params;
    if (p->fun != momoe_mailbox_cpu_stub || p->userdata == nullptr) {
        return nullptr;
    }
    const momoe_mailbox_op * m = (const momoe_mailbox_op *) p->userdata;
    return m->magic == MOMOE_MAILBOX_MAGIC ? m : nullptr;
}

bool ggml_cuda_momoe_mailbox_supported(const ggml_tensor * op) {
    const momoe_mailbox_op * m = momoe_mailbox_of(op);
    if (m == nullptr) {
        return false;
    }
    switch (m->kind) {
        case MOMOE_MAILBOX_SEND:
            return op->src[0] && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                   ggml_nelements(op->src[0]) == m->n_f32 && op->src[1] && op->src[1]->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op->src[1]) && ggml_nelements(op->src[1]) == m->n_i32;
        case MOMOE_MAILBOX_WAIT:
            return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_I32) && ggml_is_contiguous(op) &&
                   ggml_nelements(op) == m->n_f32 &&
                   (m->n_i32 == 0 || (m->dev_i32 && m->n_f32 % m->n_i32 == 0 && (m->n_f32 / m->n_i32) % 4 == 0));
        default:
            return false;
    }
}

bool ggml_cuda_momoe_mailbox(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const momoe_mailbox_op * m = momoe_mailbox_of(dst);
    if (m == nullptr) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (m->kind == MOMOE_MAILBOX_SEND) {
        momoe_mb_send<<<1, MOMOE_MB_BLOCK, 0, stream>>>((const float *) dst->src[0]->data, (const int32_t *) dst->src[1]->data,
                (float *) m->dev_f32, (int32_t *) m->dev_i32, m->dev_flag, m->dev_epoch, m->n_f32, m->n_i32);
    } else if (m->n_i32 > 0) {
        momoe_mb_wait_slots<<<m->n_i32, MOMOE_MB_BLOCK, 0, stream>>>((const float4 *) m->dev_f32,
                (const volatile int32_t *) m->dev_i32, (float4 *) dst->data, m->dev_flag, m->dev_epoch, m->dev_timeout,
                m->n_f32 / m->n_i32 / 4);
    } else {
        momoe_mb_wait<<<1, MOMOE_MB_BLOCK, 0, stream>>>((const volatile uint32_t *) m->dev_f32, (uint32_t *) dst->data, m->dev_flag,
                m->dev_epoch, m->dev_timeout, m->n_f32);
    }
    return true;
}


// ------------------------------------------------------------------------------------------------ flint's row factor
static const momoe_rowscale_op * momoe_rowscale_of(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM) {
        return nullptr;
    }
    const ggml_custom_op_params * p = (const ggml_custom_op_params *) op->op_params;
    if (p->fun != momoe_mailbox_cpu_stub || p->userdata == nullptr) {
        return nullptr;
    }
    const momoe_rowscale_op * r = (const momoe_rowscale_op *) p->userdata;
    return r->magic == MOMOE_ROWSCALE_MAGIC ? r : nullptr;
}

// one block a row: max |x| in parallel (exact in any order), then thread 0 the factor as ggml's ops one after another
static __global__ void momoe_rowscale_kernel(const float * __restrict__ x, float * __restrict__ dst, const int n,
        const float inv_limit, const float max_exp) {
    const float * row = x + (int64_t) blockIdx.x * n;
    float m = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        m = fmaxf(m, fabsf(row[i]));
    }
    __shared__ float part[32];
    m = warp_reduce_max<32>(m);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        m = warp_reduce_max<32>(m);
        if (threadIdx.x == 0) {
            float f = m * inv_limit;                         // ggml_scale(amax, 1/1024)
            f = logf(f);                                     // ggml_log
            f = f * 1.4426950408889634f;                     // ggml_scale: log2
            f = ceilf(f);                                    // ggml_ceil
            f = fminf(fmaxf(f, 0.0f), max_exp);              // ggml_clamp
            f = f * 0.6931471805599453f;                     // ggml_scale
            dst[blockIdx.x] = expf(f);                       // ggml_exp: 2^n
        }
    }
}

bool ggml_cuda_momoe_rowscale_supported(const ggml_tensor * op) {
    return momoe_rowscale_of(op) && op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) && op->src[0] &&
           op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
           ggml_nelements(op) == ggml_nrows(op->src[0]);
}

bool ggml_cuda_momoe_rowscale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const momoe_rowscale_op * r = momoe_rowscale_of(dst);
    if (r == nullptr) {
        return false;
    }
    const ggml_tensor * src = dst->src[0];
    momoe_rowscale_kernel<<<(int) ggml_nrows(src), 256, 0, ctx.stream()>>>((const float *) src->data, (float *) dst->data,
            (int) src->ne[0], r->inv_limit, r->max_exp);
    return true;
}
