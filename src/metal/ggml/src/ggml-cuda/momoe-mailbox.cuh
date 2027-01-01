#pragma once
// Momoe: the mailbox ops (include/ggml-momoe-mailbox.h)
#include "common.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-launch.cuh"

bool ggml_cuda_momoe_mailbox_supported(const ggml_tensor * op);
bool ggml_cuda_momoe_mailbox(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_momoe_rowscale_supported(const ggml_tensor * op);
bool ggml_cuda_momoe_rowscale(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
