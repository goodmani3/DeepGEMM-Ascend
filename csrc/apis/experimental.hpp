#pragma once

#include <pybind11/pybind11.h>

#include "../experimental/v41f_qkv_lora.hpp"
#include "../experimental/v41f_wv_o_proj.hpp"

namespace deep_gemm::experimental {

static void register_apis(pybind11::module_& m) {
    auto submodule = m.def_submodule("experimental", "Experimental kernels without stability guarantees");

    submodule.def("validate_attn_qkv_lora", &validate_attn_qkv_lora,
                  pybind11::arg("hidden"), pybind11::arg("rank"), pybind11::arg("head_dim"),
                  pybind11::arg("rope_dim"), pybind11::arg("heads"), pybind11::arg("quant_mode"),
                  pybind11::arg("has_bias"), pybind11::arg("weights"), pybind11::arg("scales"));
    submodule.def("prepare_attn_qkv_lora", &prepare_attn_qkv_lora, pybind11::arg("m"), pybind11::arg("n"),
                  pybind11::arg("write_qr"), pybind11::arg("input_bf16"));
    submodule.def("attn_qkv_lora", &attn_qkv_lora, pybind11::arg("x"), pybind11::arg("qkv_weight"), pybind11::arg("q_b_weight"),
                  pybind11::arg("q_norm_weight"), pybind11::arg("kv_norm_weight"), pybind11::arg("cos"), pybind11::arg("sin"),
                  pybind11::arg("slots"), pybind11::arg("q"), pybind11::arg("cache"), pybind11::arg("rows"),
                  pybind11::arg("qr"), pybind11::arg("eps"));
    submodule.def("v41f_wv_o_proj", &v41f_wv_o_proj, pybind11::arg("x"), pybind11::arg("wv_weight"),
                  pybind11::arg("o_weight"), pybind11::arg("y"));
}

} // namespace deep_gemm::experimental
