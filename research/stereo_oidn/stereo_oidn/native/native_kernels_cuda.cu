#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Half.h>
#include <c10/util/Optional.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>

namespace
{

constexpr int THREADS = 256;

template<typename scalar_t>
__device__ __forceinline__ float as_float(const scalar_t value)
{
    return static_cast<float>(value);
}

__device__ __forceinline__ void atomic_min_nonnegative(
    float* address,
    const float value)
{
    // Every accepted depth is finite and non-negative, so IEEE-754 bit order
    // is identical to unsigned integer order.
    atomicMin(
        reinterpret_cast<unsigned int*>(address),
        __float_as_uint(value));
}

struct splat_sample
{
    int64_t batch;
    int64_t y;
    int64_t x;
    int x0;
    int y0;
    float fx;
    float fy;
    float depth;
    float mask;
};

__device__ __forceinline__ bool load_splat_sample(
    const int64_t source_index,
    const float* grid,
    const int64_t grid_s0,
    const int64_t grid_s1,
    const int64_t grid_s2,
    const int64_t grid_s3,
    const float* depth,
    const int64_t depth_s0,
    const int64_t depth_s2,
    const int64_t depth_s3,
    const float* mask,
    const int64_t mask_s0,
    const int64_t mask_s2,
    const int64_t mask_s3,
    const int64_t input_height,
    const int64_t input_width,
    const int output_height,
    const int output_width,
    splat_sample& sample)
{
    const int64_t pixels_per_batch = input_height * input_width;
    sample.batch = source_index / pixels_per_batch;
    const int64_t local = source_index - sample.batch * pixels_per_batch;
    sample.y = local / input_width;
    sample.x = local - sample.y * input_width;

    const int64_t grid_offset =
        sample.batch * grid_s0 + sample.y * grid_s1 + sample.x * grid_s2;
    const float normalized_x = grid[grid_offset];
    const float normalized_y = grid[grid_offset + grid_s3];
    const int64_t depth_offset =
        sample.batch * depth_s0 + sample.y * depth_s2 + sample.x * depth_s3;
    sample.depth = depth[depth_offset];
    if(!isfinite(normalized_x) || !isfinite(normalized_y) ||
       !isfinite(sample.depth) || sample.depth < 0.0f)
        return false;
    // ``-0`` satisfies the public non-negative depth contract but its IEEE bit
    // pattern does not follow unsigned positive-float ordering for atomicMin.
    if(sample.depth == 0.0f) sample.depth = 0.0f;

    if(mask)
    {
        const int64_t mask_offset =
            sample.batch * mask_s0 + sample.y * mask_s2 + sample.x * mask_s3;
        sample.mask = mask[mask_offset];
        // Match torch.clamp for infinities while making NaN an explicit veto:
        // +Inf becomes one; -Inf, NaN, and non-positive values become zero.
        if(isnan(sample.mask) || sample.mask <= 0.0f) return false;
        sample.mask = fminf(sample.mask, 1.0f);
    }
    else sample.mask = 1.0f;

    const float pixel_x =
        ((normalized_x + 1.0f) * float(output_width) - 1.0f) * 0.5f;
    const float pixel_y =
        ((normalized_y + 1.0f) * float(output_height) - 1.0f) * 0.5f;
    // Outside this open interval every bilinear corner is either out of bounds
    // or has exactly zero weight. The check also prevents integer overflow.
    if(pixel_x <= -1.0f || pixel_x >= float(output_width) ||
       pixel_y <= -1.0f || pixel_y >= float(output_height))
        return false;

    sample.x0 = __float2int_rd(pixel_x);
    sample.y0 = __float2int_rd(pixel_y);
    sample.fx = pixel_x - float(sample.x0);
    sample.fy = pixel_y - float(sample.y0);
    return true;
}

__global__ void splat_min_depth_kernel(
    const float* grid,
    const int64_t grid_s0,
    const int64_t grid_s1,
    const int64_t grid_s2,
    const int64_t grid_s3,
    const float* depth,
    const int64_t depth_s0,
    const int64_t depth_s2,
    const int64_t depth_s3,
    const float* mask,
    const int64_t mask_s0,
    const int64_t mask_s2,
    const int64_t mask_s3,
    const int64_t source_count,
    const int64_t input_height,
    const int64_t input_width,
    const int output_height,
    const int output_width,
    float* min_depth)
{
    const int64_t source_index =
        int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(source_index >= source_count) return;

    splat_sample sample;
    if(!load_splat_sample(
           source_index,
           grid,
           grid_s0,
           grid_s1,
           grid_s2,
           grid_s3,
           depth,
           depth_s0,
           depth_s2,
           depth_s3,
           mask,
           mask_s0,
           mask_s2,
           mask_s3,
           input_height,
           input_width,
           output_height,
           output_width,
           sample))
        return;

#pragma unroll
    for(int oy = 0; oy < 2; ++oy)
    {
#pragma unroll
        for(int ox = 0; ox < 2; ++ox)
        {
            const int px = sample.x0 + ox;
            const int py = sample.y0 + oy;
            const float wx = ox ? sample.fx : 1.0f - sample.fx;
            const float wy = oy ? sample.fy : 1.0f - sample.fy;
            const float weight = wx * wy;
            if(px < 0 || px >= output_width || py < 0 ||
               py >= output_height || weight <= 0.0f)
                continue;
            const int64_t destination =
                (sample.batch * output_height + py) * output_width + px;
            atomic_min_nonnegative(min_depth + destination, sample.depth);
        }
    }
}

template<typename value_t>
__global__ void splat_accumulate_kernel(
    const value_t* values,
    const int64_t value_s0,
    const int64_t value_s1,
    const int64_t value_s2,
    const int64_t value_s3,
    const float* grid,
    const int64_t grid_s0,
    const int64_t grid_s1,
    const int64_t grid_s2,
    const int64_t grid_s3,
    const float* depth,
    const int64_t depth_s0,
    const int64_t depth_s2,
    const int64_t depth_s3,
    const float* mask,
    const int64_t mask_s0,
    const int64_t mask_s2,
    const int64_t mask_s3,
    const int64_t work_count,
    const int64_t channels,
    const int64_t input_height,
    const int64_t input_width,
    const int output_height,
    const int output_width,
    const float depth_epsilon,
    const float* min_depth,
    float* numerator,
    float* denominator)
{
    const int64_t work_index =
        int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(work_index >= work_count) return;
    const int64_t channel = work_index % channels;
    const int64_t source_index = work_index / channels;

    splat_sample sample;
    if(!load_splat_sample(
           source_index,
           grid,
           grid_s0,
           grid_s1,
           grid_s2,
           grid_s3,
           depth,
           depth_s0,
           depth_s2,
           depth_s3,
           mask,
           mask_s0,
           mask_s2,
           mask_s3,
           input_height,
           input_width,
           output_height,
           output_width,
           sample))
        return;

    const int64_t value_offset = sample.batch * value_s0 +
        channel * value_s1 + sample.y * value_s2 + sample.x * value_s3;
    const float source_value = as_float(values[value_offset]);

#pragma unroll
    for(int oy = 0; oy < 2; ++oy)
    {
#pragma unroll
        for(int ox = 0; ox < 2; ++ox)
        {
            const int px = sample.x0 + ox;
            const int py = sample.y0 + oy;
            const float wx = ox ? sample.fx : 1.0f - sample.fx;
            const float wy = oy ? sample.fy : 1.0f - sample.fy;
            const float corner_weight = wx * wy;
            if(px < 0 || px >= output_width || py < 0 ||
               py >= output_height || corner_weight <= 0.0f)
                continue;
            const int64_t destination =
                (sample.batch * output_height + py) * output_width + px;
            // Routing stays FP32 even when feature activations are FP16.
            const float winner_depth_limit =
                min_depth[destination] + depth_epsilon;
            if(sample.depth > winner_depth_limit) continue;
            const float winner_weight = corner_weight * sample.mask;
            atomicAdd(
                numerator + destination * channels + channel,
                source_value * winner_weight);
            if(channel == 0) atomicAdd(denominator + destination, winner_weight);
        }
    }
}

template<typename scalar_t>
__global__ void splat_normalize_kernel(
    const float* numerator,
    const float* denominator,
    scalar_t* output,
    const int64_t output_s0,
    const int64_t output_s1,
    const int64_t output_s2,
    const int64_t output_s3,
    scalar_t* valid,
    scalar_t* support,
    const int64_t work_count,
    const int64_t channels,
    const int output_height,
    const int output_width,
    const float denominator_epsilon)
{
    const int64_t work_index =
        int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(work_index >= work_count) return;
    const int64_t channel = work_index % channels;
    const int64_t destination = work_index / channels;
    const int64_t x = destination % output_width;
    const int64_t row = destination / output_width;
    const int64_t y = row % output_height;
    const int64_t batch = row / output_height;
    const float weight = denominator[destination];
    const float value = weight > 0.0f ?
        numerator[work_index] / fmaxf(weight, denominator_epsilon) : 0.0f;
    const int64_t output_offset = batch * output_s0 + channel * output_s1 +
        y * output_s2 + x * output_s3;
    output[output_offset] = static_cast<scalar_t>(value);
    if(channel == 0)
    {
        valid[destination] = static_cast<scalar_t>(weight > 0.0f ? 1.0f : 0.0f);
        support[destination] = static_cast<scalar_t>(weight);
    }
}

template<typename value_t>
__global__ void gather_center_kernel(
    const value_t* center,
    const int64_t center_s0,
    const int64_t center_s1,
    const int64_t center_s2,
    const int64_t center_s3,
    const float* grid,
    const int64_t grid_s0,
    const int64_t grid_s1,
    const int64_t grid_s2,
    const int64_t grid_s3,
    const int64_t grid_s4,
    const float* mask,
    const int64_t mask_s0,
    const int64_t mask_s1,
    const int64_t mask_s3,
    const int64_t mask_s4,
    value_t* output,
    const int64_t output_s0,
    const int64_t output_s1,
    const int64_t output_s2,
    const int64_t output_s3,
    const int64_t output_s4,
    value_t* valid,
    const int64_t work_count,
    const int64_t channels,
    const int64_t center_height,
    const int64_t center_width,
    const int64_t output_height,
    const int64_t output_width)
{
    const int64_t work_index =
        int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if(work_index >= work_count) return;
    const int64_t channel = work_index % channels;
    const int64_t pixel_index = work_index / channels;
    const int64_t x = pixel_index % output_width;
    const int64_t row = pixel_index / output_width;
    const int64_t y = row % output_height;
    const int64_t eye_row = row / output_height;
    const int64_t eye = eye_row % 2;
    const int64_t batch = eye_row / 2;
    const int64_t output_offset = batch * output_s0 + eye * output_s1 +
        channel * output_s2 + y * output_s3 + x * output_s4;

    const int64_t grid_offset = batch * grid_s0 + eye * grid_s1 +
        y * grid_s2 + x * grid_s3;
    const float normalized_x = grid[grid_offset];
    const float normalized_y = grid[grid_offset + grid_s4];
    const bool inside = isfinite(normalized_x) && isfinite(normalized_y) &&
        fabsf(normalized_x) <= 1.0f && fabsf(normalized_y) <= 1.0f;
    float effective = inside ? 1.0f : 0.0f;
    if(mask && inside)
    {
        const int64_t mask_offset = batch * mask_s0 + eye * mask_s1 +
            y * mask_s3 + x * mask_s4;
        const float mask_value = mask[mask_offset];
        effective = (!isnan(mask_value) && mask_value > 0.0f) ?
            fminf(mask_value, 1.0f) : 0.0f;
    }
    if(channel == 0) valid[pixel_index] = static_cast<value_t>(effective);
    if(effective <= 0.0f)
    {
        output[output_offset] = static_cast<value_t>(0.0f);
        return;
    }

    const float source_x =
        ((normalized_x + 1.0f) * float(center_width) - 1.0f) * 0.5f;
    const float source_y =
        ((normalized_y + 1.0f) * float(center_height) - 1.0f) * 0.5f;
    const int x0 = __float2int_rd(source_x);
    const int y0 = __float2int_rd(source_y);
    const float fx = source_x - float(x0);
    const float fy = source_y - float(y0);
    float sampled = 0.0f;

#pragma unroll
    for(int oy = 0; oy < 2; ++oy)
    {
#pragma unroll
        for(int ox = 0; ox < 2; ++ox)
        {
            const int px = x0 + ox;
            const int py = y0 + oy;
            if(px < 0 || px >= center_width || py < 0 || py >= center_height)
                continue;
            const float wx = ox ? fx : 1.0f - fx;
            const float wy = oy ? fy : 1.0f - fy;
            const int64_t center_offset = batch * center_s0 +
                channel * center_s1 + py * center_s2 + px * center_s3;
            sampled += as_float(center[center_offset]) * wx * wy;
        }
    }
    output[output_offset] = static_cast<value_t>(sampled * effective);
}

at::Tensor empty_feature_4d(
    const at::Tensor& reference,
    const int64_t batch,
    const int64_t channels,
    const int64_t height,
    const int64_t width)
{
    if(reference.is_contiguous(at::MemoryFormat::ChannelsLast))
    {
        return at::empty({batch, height, width, channels}, reference.options())
            .permute({0, 3, 1, 2});
    }
    return at::empty({batch, channels, height, width}, reference.options());
}

at::Tensor empty_stereo_feature_5d(
    const at::Tensor& reference,
    const int64_t batch,
    const int64_t channels,
    const int64_t height,
    const int64_t width)
{
    if(reference.is_contiguous(at::MemoryFormat::ChannelsLast))
    {
        return at::empty({batch, 2, height, width, channels}, reference.options())
            .permute({0, 1, 4, 2, 3});
    }
    return at::empty({batch, 2, channels, height, width}, reference.options());
}

void require_float_or_half(const at::Tensor& value, const char* name)
{
    TORCH_CHECK(
        value.scalar_type() == at::kFloat || value.scalar_type() == at::kHalf,
        name,
        " must have dtype float16 or float32");
}

} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> depth_aware_splat_cuda(
    const at::Tensor& values,
    const at::Tensor& forward_grid,
    const at::Tensor& depth,
    const c10::optional<at::Tensor>& mask,
    const int64_t output_height,
    const int64_t output_width,
    const double depth_epsilon)
{
    TORCH_CHECK(values.is_cuda(), "values must be a CUDA tensor");
    TORCH_CHECK(forward_grid.is_cuda(), "forward_grid must be a CUDA tensor");
    TORCH_CHECK(depth.is_cuda(), "depth must be a CUDA tensor");
    TORCH_CHECK(values.dim() == 4, "values must be [N,C,H,W]");
    TORCH_CHECK(forward_grid.dim() == 4, "forward_grid must be [N,H,W,2]");
    TORCH_CHECK(depth.dim() == 4, "depth must be [N,1,H,W]");
    TORCH_CHECK(output_height > 0 && output_width > 0, "invalid output size");
    TORCH_CHECK(
        std::isfinite(depth_epsilon) && depth_epsilon >= 0.0,
        "depth_epsilon must be finite and non-negative");
    require_float_or_half(values, "values");
    TORCH_CHECK(
        forward_grid.scalar_type() == at::kFloat &&
            depth.scalar_type() == at::kFloat,
        "routing tensors must have dtype float32");
    TORCH_CHECK(
        forward_grid.device() == values.device() && depth.device() == values.device(),
        "routing tensors must share the values device");

    const int64_t batch = values.size(0);
    const int64_t channels = values.size(1);
    const int64_t input_height = values.size(2);
    const int64_t input_width = values.size(3);
    TORCH_CHECK(batch > 0 && channels > 0, "values must be non-empty");
    TORCH_CHECK(
        forward_grid.sizes() ==
            at::IntArrayRef({batch, input_height, input_width, int64_t(2)}),
        "forward_grid shape must match values");
    TORCH_CHECK(
        depth.sizes() ==
            at::IntArrayRef({batch, int64_t(1), input_height, input_width}),
        "depth shape must be [N,1,H,W]");
    if(mask.has_value())
    {
        TORCH_CHECK(mask->is_cuda(), "mask must be a CUDA tensor");
        TORCH_CHECK(mask->device() == values.device(), "mask device mismatch");
        TORCH_CHECK(mask->scalar_type() == at::kFloat, "mask must be float32");
        TORCH_CHECK(mask->sizes() == depth.sizes(), "mask shape must match depth");
    }

    c10::cuda::CUDAGuard device_guard(values.device());
    auto float_options = values.options().dtype(at::kFloat);
    const int64_t destination_count = batch * output_height * output_width;
    const int64_t source_count = batch * input_height * input_width;
    auto min_depth = at::full(
        {destination_count},
        std::numeric_limits<float>::infinity(),
        float_options);
    auto numerator = at::zeros({destination_count * channels}, float_options);
    auto denominator = at::zeros({destination_count}, float_options);
    auto output = empty_feature_4d(
        values, batch, channels, output_height, output_width);
    auto valid = at::empty(
        {batch, int64_t(1), output_height, output_width}, values.options());
    auto support = at::empty_like(valid);
    const auto stream = at::cuda::getCurrentCUDAStream(values.get_device());

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
        values.scalar_type(), "depth_aware_splat_cuda", [&]
        {
            const float* mask_pointer =
                mask.has_value() ? mask->data_ptr<float>() : nullptr;
            const int64_t mask_s0 = mask.has_value() ? mask->stride(0) : 0;
            const int64_t mask_s2 = mask.has_value() ? mask->stride(2) : 0;
            const int64_t mask_s3 = mask.has_value() ? mask->stride(3) : 0;

            splat_min_depth_kernel<<<
                (source_count + THREADS - 1) / THREADS,
                THREADS,
                0,
                stream>>>(
                forward_grid.data_ptr<float>(),
                forward_grid.stride(0),
                forward_grid.stride(1),
                forward_grid.stride(2),
                forward_grid.stride(3),
                depth.data_ptr<float>(),
                depth.stride(0),
                depth.stride(2),
                depth.stride(3),
                mask_pointer,
                mask_s0,
                mask_s2,
                mask_s3,
                source_count,
                input_height,
                input_width,
                int(output_height),
                int(output_width),
                min_depth.data_ptr<float>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            const int64_t accumulation_work = source_count * channels;
            splat_accumulate_kernel<scalar_t><<<
                (accumulation_work + THREADS - 1) / THREADS,
                THREADS,
                0,
                stream>>>(
                values.data_ptr<scalar_t>(),
                values.stride(0),
                values.stride(1),
                values.stride(2),
                values.stride(3),
                forward_grid.data_ptr<float>(),
                forward_grid.stride(0),
                forward_grid.stride(1),
                forward_grid.stride(2),
                forward_grid.stride(3),
                depth.data_ptr<float>(),
                depth.stride(0),
                depth.stride(2),
                depth.stride(3),
                mask_pointer,
                mask_s0,
                mask_s2,
                mask_s3,
                accumulation_work,
                channels,
                input_height,
                input_width,
                int(output_height),
                int(output_width),
                float(depth_epsilon),
                min_depth.data_ptr<float>(),
                numerator.data_ptr<float>(),
                denominator.data_ptr<float>());
            C10_CUDA_KERNEL_LAUNCH_CHECK();

            const int64_t normalize_work = destination_count * channels;
            const float denominator_epsilon =
                std::numeric_limits<float>::epsilon();
            splat_normalize_kernel<scalar_t><<<
                (normalize_work + THREADS - 1) / THREADS,
                THREADS,
                0,
                stream>>>(
                numerator.data_ptr<float>(),
                denominator.data_ptr<float>(),
                output.data_ptr<scalar_t>(),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                output.stride(3),
                valid.data_ptr<scalar_t>(),
                support.data_ptr<scalar_t>(),
                normalize_work,
                channels,
                int(output_height),
                int(output_width),
                denominator_epsilon);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    return {output, valid, support};
}

std::tuple<at::Tensor, at::Tensor> gather_center_to_eyes_cuda(
    const at::Tensor& center,
    const at::Tensor& grid,
    const c10::optional<at::Tensor>& mask)
{
    TORCH_CHECK(center.is_cuda(), "center must be a CUDA tensor");
    TORCH_CHECK(grid.is_cuda(), "grid must be a CUDA tensor");
    TORCH_CHECK(center.dim() == 4, "center must be [B,C,H,W]");
    TORCH_CHECK(grid.dim() == 5, "grid must be [B,2,H,W,2]");
    require_float_or_half(center, "center");
    TORCH_CHECK(grid.scalar_type() == at::kFloat, "grid must be float32");
    TORCH_CHECK(grid.device() == center.device(), "grid device mismatch");

    const int64_t batch = center.size(0);
    const int64_t channels = center.size(1);
    const int64_t center_height = center.size(2);
    const int64_t center_width = center.size(3);
    TORCH_CHECK(batch > 0 && channels > 0, "center must be non-empty");
    TORCH_CHECK(
        grid.size(0) == batch && grid.size(1) == 2 && grid.size(4) == 2,
        "grid must be [B,2,H,W,2]");
    const int64_t output_height = grid.size(2);
    const int64_t output_width = grid.size(3);
    TORCH_CHECK(output_height > 0 && output_width > 0, "grid must be non-empty");
    if(mask.has_value())
    {
        TORCH_CHECK(mask->is_cuda(), "mask must be a CUDA tensor");
        TORCH_CHECK(mask->device() == center.device(), "mask device mismatch");
        TORCH_CHECK(mask->scalar_type() == at::kFloat, "mask must be float32");
        TORCH_CHECK(
            mask->dim() == 5 && mask->size(0) == batch && mask->size(1) == 2 &&
                mask->size(2) == 1 && mask->size(3) == output_height &&
                mask->size(4) == output_width,
            "mask must be [B,2,1,H,W]");
    }

    c10::cuda::CUDAGuard device_guard(center.device());
    auto output = empty_stereo_feature_5d(
        center, batch, channels, output_height, output_width);
    auto valid = at::empty(
        {batch, int64_t(2), int64_t(1), output_height, output_width},
        center.options());
    const int64_t pixel_count = batch * 2 * output_height * output_width;
    const int64_t work_count = pixel_count * channels;
    const auto stream = at::cuda::getCurrentCUDAStream(center.get_device());

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
        center.scalar_type(), "gather_center_to_eyes_cuda", [&]
        {
            const float* mask_pointer =
                mask.has_value() ? mask->data_ptr<float>() : nullptr;
            const int64_t mask_s0 = mask.has_value() ? mask->stride(0) : 0;
            const int64_t mask_s1 = mask.has_value() ? mask->stride(1) : 0;
            const int64_t mask_s3 = mask.has_value() ? mask->stride(3) : 0;
            const int64_t mask_s4 = mask.has_value() ? mask->stride(4) : 0;
            gather_center_kernel<scalar_t><<<
                (work_count + THREADS - 1) / THREADS,
                THREADS,
                0,
                stream>>>(
                center.data_ptr<scalar_t>(),
                center.stride(0),
                center.stride(1),
                center.stride(2),
                center.stride(3),
                grid.data_ptr<float>(),
                grid.stride(0),
                grid.stride(1),
                grid.stride(2),
                grid.stride(3),
                grid.stride(4),
                mask_pointer,
                mask_s0,
                mask_s1,
                mask_s3,
                mask_s4,
                output.data_ptr<scalar_t>(),
                output.stride(0),
                output.stride(1),
                output.stride(2),
                output.stride(3),
                output.stride(4),
                valid.data_ptr<scalar_t>(),
                work_count,
                channels,
                center_height,
                center_width,
                output_height,
                output_width);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        });
    return {output, valid};
}
