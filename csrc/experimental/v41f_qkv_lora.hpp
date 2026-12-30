#pragma once

#include <cmath>
#include <torch/torch.h>
#include <deep_gemm/experimental/v41f_qkv_lora.hpp>
#include "../jit/jit.hpp"
#include "../utils/math.hpp"

namespace deep_gemm::experimental {

// Validate the original projections before byte views and concatenation erase their types.
static void validate_attn_qkv_lora(
    int64_t hidden, int64_t rank, int64_t head_dim, int64_t rope_dim, int64_t heads,
    const std::string& quant_mode, bool has_bias, const std::vector<torch::Tensor>& weights,
    const std::vector<torch::Tensor>& scales
) {
    DJ_HOST_ASSERT(hidden == 5120 && rank == 1280 && head_dim == 512 && rope_dim == 64,
                "attn_qkv_lora expects hidden/rank/head/rope = 5120/1280/512/64");
    DJ_HOST_ASSERT(heads == 16 || heads == 64, "attn_qkv_lora supports 16 or 64 local heads");
    DJ_HOST_ASSERT(quant_mode == "w8a8mxfloat8", "attn_qkv_lora requires MXFP8 projections");
    DJ_HOST_ASSERT(!has_bias, "attn_qkv_lora does not support projection bias");
    DJ_HOST_ASSERT(weights.size() == 3 && scales.size() == 3, "Expected Q-A, KV and Q-B weights and scales");
    for (size_t i = 0; i < weights.size(); ++i) {
        DJ_HOST_ASSERT(weights[i].scalar_type() == at::kFloat8_e4m3fn && scales[i].element_size() == 1,
                    "Expected E4M3 weights and byte MX scales at projection {}", i);
    }
}

static std::string qkv_lora_code(int64_t m, int64_t n, bool write_qr, bool input_bf16) {
    DJ_HOST_ASSERT(m > 0 and m < 65536);
    DJ_HOST_ASSERT(n == 16 * 512 or n == 64 * 512);
    const uint32_t block_m = std::min<int64_t>(aligned(m, FRAC_MN), 256);
    return std::format(R"(
#include <deep_gemm/experimental/v41f_qkv_lora.hpp>

using namespace deep_gemm::experimental;
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&attn_qkv_lora_kernel<{}, {}, {}, {}, {}>);
}}
)", n, block_m, m <= block_m, write_qr, input_bf16);
}

static void prepare_attn_qkv_lora(int64_t m, int64_t n, bool write_qr, bool input_bf16) {
    const auto code = qkv_lora_code(m, n, write_qr, input_bf16);
    if (runtime->get_dry_run())
        jit->compile_without_load("attn_qkv_lora", code);
    else
        jit->compile("attn_qkv_lora", code);
}

static void attn_qkv_lora(
    const std::pair<torch::Tensor, torch::Tensor>& x,
    const std::pair<torch::Tensor, torch::Tensor>& qkv_weight,
    const std::pair<torch::Tensor, torch::Tensor>& q_b_weight,
    const torch::Tensor& q_norm_weight, const torch::Tensor& kv_norm_weight,
    const torch::Tensor& cos, const torch::Tensor& sin, const torch::Tensor& slots,
    const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& rows,
    const torch::Tensor& qr, double eps
) {
    DJ_HOST_ASSERT(std::isfinite(eps) && eps > 0, "attn_qkv_lora requires finite positive RMSNorm epsilon");
    DJ_HOST_ASSERT(x.first.dim() == 2 && q_b_weight.first.dim() == 2, "Expected 2D input and Q-B weight");
    DJ_HOST_ASSERT(x.first.device().type() == at::kPrivateUse1, "attn_qkv_lora expects NPU tensors");
    // Validate device placement and problem dimensions
    constexpr uint32_t kHidden = 5120, kQLoraDim = 1280, kKVLatentDim = 512,
                       kRopeDim = 64, kQKVDim = kQLoraDim + kKVLatentDim;
    constexpr uint32_t kKVCacheSlotBytes = kKVLatentDim + (kKVLatentDim / (MX_SF_DIVISOR / 2)) * sizeof(uint16_t);
    static_assert(kKVCacheSlotBytes == 544);
    DJ_HOST_ASSERT(runtime->get_num_sms() == kNumAICores);
    const bool input_bf16 = x.first.scalar_type() == at::kBFloat16;
    const int64_t m = x.first.size(0), n = q_b_weight.first.size(0);
    const bool write_qr = qr.numel() > 0;
    const auto code = qkv_lora_code(m, n, write_qr, input_bf16);
    DJ_HOST_ASSERT(q.sizes() == at::IntArrayRef({m, n}));
    for (const auto& t: {x.first, x.second, qkv_weight.first, qkv_weight.second, q_b_weight.first,
                         q_b_weight.second, q_norm_weight, kv_norm_weight, cos, sin, slots, q, cache, rows})
        DJ_HOST_ASSERT(t.device() == x.first.device());
    if (write_qr)
        DJ_HOST_ASSERT(qr.device() == x.first.device());

    // Validate projection and normalization tensors; GM inputs may be byte-aligned
    DJ_HOST_ASSERT(x.first.sizes() == at::IntArrayRef({m, kHidden}));
    DJ_HOST_ASSERT(qkv_weight.first.sizes() == at::IntArrayRef({kQKVDim, kHidden}));
    DJ_HOST_ASSERT(q_b_weight.first.sizes() == at::IntArrayRef({n, kQLoraDim}));
    for (const auto& [data, sf]: {qkv_weight, q_b_weight}) {
        DJ_HOST_ASSERT(data.scalar_type() == at::kFloat8_e4m3fn and data.is_contiguous());
        DJ_HOST_ASSERT(sf.scalar_type() == at::kShort and
                       sf.sizes() == at::IntArrayRef({data.size(0), data.size(1) / MX_SF_DIVISOR}));
    }
    if (input_bf16) {
        // Builtin dynamic MX quantization: x is BF16; kernel emits FP8 + packed
        // UE8M0 int16 scale workspace, so x.second is unused (empty placeholder).
        DJ_HOST_ASSERT(x.first.is_contiguous() and x.second.scalar_type() == at::kShort);
        DJ_HOST_ASSERT(x.second.numel() == 0);
    } else {
        // External npu_dynamic_mx_quant path: x_sf is row-major [m, 80] int16.
        DJ_HOST_ASSERT(x.first.scalar_type() == at::kFloat8_e4m3fn and x.first.is_contiguous());
        DJ_HOST_ASSERT(x.second.scalar_type() == at::kShort and
                       x.second.sizes() == at::IntArrayRef({m, kHidden / MX_SF_DIVISOR}));
        DJ_HOST_ASSERT(x.second.stride(1) == 1 and x.second.stride(0) >= kHidden / MX_SF_DIVISOR
                       and x.second.stride(0) <= UINT32_MAX);
    }
    // Weight scales stay MN-major, pre-transposed once at model init.
    DJ_HOST_ASSERT(qkv_weight.second.stride(0) == 1 and qkv_weight.second.stride(1) == kQKVDim);
    DJ_HOST_ASSERT(q_b_weight.second.stride(0) == 1 and q_b_weight.second.stride(1) == n);
    for (const auto& t: {q_norm_weight, kv_norm_weight, q})
        DJ_HOST_ASSERT(t.scalar_type() == at::kBFloat16 and t.is_contiguous());
    DJ_HOST_ASSERT(slots.scalar_type() == at::kInt or slots.scalar_type() == at::kLong);
    const bool write_cache = cache.numel() != 0, write_rows = rows.numel() != 0;
    DJ_HOST_ASSERT(write_cache or write_rows);
    DJ_HOST_ASSERT(slots.is_contiguous() and slots.sizes() == at::IntArrayRef({write_cache ? m : 0}));
    DJ_HOST_ASSERT(q_norm_weight.sizes() == at::IntArrayRef({kQLoraDim}));
    DJ_HOST_ASSERT(kv_norm_weight.sizes() == at::IntArrayRef({kKVLatentDim}));
    DJ_HOST_ASSERT(reinterpret_cast<uintptr_t>(q.data_ptr()) % 32 == 0);

    // Validate per-token RoPE rows, optional row output and CANN paged KV cache layout
    DJ_HOST_ASSERT(cos.dim() == 2 and cos.size(0) == m and cos.size(1) == kRopeDim);
    DJ_HOST_ASSERT(sin.dim() == 2 and sin.size(0) == m and sin.size(1) == kRopeDim);
    DJ_HOST_ASSERT(cos.scalar_type() == at::kFloat and cos.is_contiguous());
    DJ_HOST_ASSERT(sin.scalar_type() == at::kFloat and sin.is_contiguous());
    DJ_HOST_ASSERT(rows.scalar_type() == at::kByte and rows.is_contiguous());
    DJ_HOST_ASSERT(not write_rows or rows.sizes() == at::IntArrayRef({m, kKVCacheSlotBytes}));
    if (write_qr)
        DJ_HOST_ASSERT(qr.scalar_type() == at::kBFloat16 and qr.is_contiguous() and qr.sizes() == at::IntArrayRef({m, kQLoraDim}));
    DJ_HOST_ASSERT(cache.scalar_type() == at::kByte);
    int64_t num_slots = 0;
    if (write_cache) {
        DJ_HOST_ASSERT(cache.dim() == 4 and cache.size(0) > 0 and cache.size(1) > 0);
        DJ_HOST_ASSERT(cache.size(2) == 1 and cache.size(3) == kKVCacheSlotBytes);
        DJ_HOST_ASSERT(cache.stride(1) == kKVCacheSlotBytes and cache.stride(3) == 1);
        DJ_HOST_ASSERT(cache.stride(0) >= cache.size(1) * kKVCacheSlotBytes and cache.stride(0) <= UINT32_MAX);
        num_slots = cache.size(0) * cache.size(1);
        DJ_HOST_ASSERT(num_slots <= UINT32_MAX);
    }

    // Compile and launch the fused kernel.
    if (runtime->get_dry_run()) {
        jit->compile_without_load("attn_qkv_lora", code);
        return;
    }
    const auto kernel = jit->compile("attn_qkv_lora", code);
    const auto qkv = torch::empty({m, kQKVDim}, q.options());
    const auto qa = torch::empty({m, kQLoraDim}, x.first.options().dtype(at::kFloat8_e4m3fn));
    const auto qa_sf = torch::empty({m, kQLoraDim / MX_SF_DIVISOR}, x.second.options().dtype(at::kShort));
    // Builtin MX quant workspace: [m, 5120] FP8 E4M3 payload + [m, 80] int16
    // packed UE8M0 pair scales. External path reuses caller's tensors directly.
    const auto x_fp8 = input_bf16
        ? torch::empty({m, kHidden}, x.first.options().dtype(at::kFloat8_e4m3fn))
        : x.first;
    const auto x_sf = input_bf16
        ? torch::empty({m, kHidden / MX_SF_DIVISOR}, x.first.options().dtype(at::kShort))
        : x.second;
    launch_replicated(kernel, {.num_blocks = kNumAICores}, QKVLoRAArgs{
        .x = x_fp8.data_ptr(), .x_sf = x_sf.data_ptr(),
        .x_bf16 = input_bf16 ? x.first.data_ptr() : nullptr,
        .wa = qkv_weight.first.data_ptr(), .wa_sf = qkv_weight.second.data_ptr(),
        .qkv = qkv.data_ptr(), .wb = q_b_weight.first.data_ptr(),
        .shape_m = uint32_t(m), .x_sf_stride = uint32_t(x_sf.stride(0)),
        .eps_hi = float(eps), .eps_lo = float(eps - double(float(eps))),
        .qa = qa.data_ptr(), .qa_sf = qa_sf.data_ptr(), .wb_sf = q_b_weight.second.data_ptr(),
        .q = q.data_ptr(), .qw = q_norm_weight.data_ptr(), .kw = kv_norm_weight.data_ptr(),
        .cos = cos.data_ptr(), .sin = sin.data_ptr(), .slots = write_cache ? slots.data_ptr() : nullptr,
        .cache = write_cache ? cache.data_ptr() : nullptr,
        .rows = write_rows ? rows.data_ptr() : nullptr, .qr = write_qr ? qr.data_ptr() : nullptr,
        .num_slots = uint32_t(num_slots), .cache_block_size = write_cache ? uint32_t(cache.size(1)) : 1u,
        .cache_page_stride_bytes = write_cache ? uint32_t(cache.stride(0)) : 0u,
        .slots_is_int64 = uint32_t(slots.scalar_type() == at::kLong)});
}

} // namespace deep_gemm::experimental
