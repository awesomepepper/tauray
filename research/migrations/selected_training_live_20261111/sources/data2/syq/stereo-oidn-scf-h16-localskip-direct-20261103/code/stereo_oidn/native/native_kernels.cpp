#include <torch/extension.h>

#include <tuple>

std::tuple<at::Tensor, at::Tensor, at::Tensor> depth_aware_splat_cuda(
    const at::Tensor& values,
    const at::Tensor& forward_grid,
    const at::Tensor& depth,
    const c10::optional<at::Tensor>& mask,
    int64_t output_height,
    int64_t output_width,
    double depth_epsilon);

std::tuple<at::Tensor, at::Tensor> gather_center_to_eyes_cuda(
    const at::Tensor& center,
    const at::Tensor& grid,
    const c10::optional<at::Tensor>& mask);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module)
{
    module.def(
        "depth_aware_splat",
        &depth_aware_splat_cuda,
        "Two-pass depth-aware forward splat (CUDA; FP32 routing)",
        py::arg("values"),
        py::arg("forward_grid"),
        py::arg("depth"),
        py::arg("mask") = c10::nullopt,
        py::arg("output_height"),
        py::arg("output_width"),
        py::arg("depth_epsilon") = 1.0e-6);
    module.def(
        "gather_center_to_eyes",
        &gather_center_to_eyes_cuda,
        "Bilinear center-to-two-eyes gather (CUDA; FP32 routing)",
        py::arg("center"),
        py::arg("grid"),
        py::arg("mask") = c10::nullopt);
}
