#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <config/model_config.hpp>
#include <opencv2/core.hpp>

namespace ppcpp {

// Non-owning description of a single float32 tensor input.
//
// `data` must stay valid for the duration of the ONNXSession::run call that
// uses it. The constructor validates the shape, element count (overflow-safe)
// and metadata so that run() can trust the invariant.
struct TensorInput {
    const float* data;
    std::size_t size;
    std::vector<int64_t> shape;
    std::string name;

    TensorInput(
        const float* data,
        std::vector<int64_t> shape,
        std::string name
    );

    [[nodiscard]]
    std::size_t element_count() const noexcept {
        return size;
    }
};

// Build a TensorInput from a continuous CV_32FC1 cv::Mat.
// A cv::Mat always has depth >= 2, so its shape mirrors mat.size[i].
inline TensorInput make_tensor_input(
    const cv::Mat& mat,
    std::string name
) {
    if (mat.empty())
        throw std::invalid_argument("Input Mat is empty");

    if (mat.type() != CV_32F)
        throw std::invalid_argument("Input Mat must be CV_32F");

    if (!mat.isContinuous())
        throw std::invalid_argument("Input Mat must be continuous");

    std::vector<int64_t> shape;
    shape.reserve(static_cast<std::size_t>(mat.dims));

    for (int i = 0; i < mat.dims; ++i) {
        shape.push_back(static_cast<int64_t>(mat.size[i]));
    }

    return TensorInput(mat.ptr<float>(), std::move(shape), std::move(name));
}

// Build a TensorInput from a cv::Mat using an explicit shape (e.g. to express
// a 1-D tensor `[N]` or to drop/insert singleton dimensions). The product of
// `shape` must match mat.total().
inline TensorInput make_tensor_input(
    const cv::Mat& mat,
    std::string name,
    std::vector<int64_t> shape
) {
    if (mat.empty())
        throw std::invalid_argument("Input Mat is empty");

    if (mat.type() != CV_32F)
        throw std::invalid_argument("Input Mat must be CV_32F");

    if (!mat.isContinuous())
        throw std::invalid_argument("Input Mat must be continuous");

    TensorInput input(mat.ptr<float>(), std::move(shape), std::move(name));

    if (input.size != mat.total()) {
        throw std::invalid_argument(
            "Input '" + input.name + "' shape element count (" +
            std::to_string(input.size) + ") does not match Mat total (" +
            std::to_string(mat.total()) + ")"
        );
    }

    return input;
}


class ONNXSession {
public:
    explicit ONNXSession(
        const std::string& model_path,
        const ModelConfig& config = {}
    );

    // Runs the model. If `output_names` is empty, all model outputs are
    // returned in the model's declaration order.
    [[nodiscard]]
    std::vector<Ort::Value> run(
        const std::vector<TensorInput>& inputs,
        const std::vector<std::string>& output_names = {}
    );

    [[nodiscard]]
    std::size_t input_count() const noexcept {
        return m_input_names.size();
    }

    [[nodiscard]]
    std::size_t output_count() const noexcept {
        return m_output_names.size();
    }

    [[nodiscard]]
    const std::vector<std::string>& input_names() const noexcept {
        return m_input_names;
    }

    [[nodiscard]]
    const std::vector<std::string>& output_names() const noexcept {
        return m_output_names;
    }

    ONNXSession(const ONNXSession&) = delete;
    ONNXSession& operator=(const ONNXSession&) = delete;

    ONNXSession(ONNXSession&&) = default;
    ONNXSession& operator=(ONNXSession&&) = default;

private:
    static Ort::SessionOptions make_options(
        const ModelConfig& config
    );

    static Ort::MemoryInfo make_memory_info(
        const ModelConfig& config
    );

    Ort::SessionOptions m_options;
    Ort::Session m_session;
    Ort::MemoryInfo m_memory_info;

    std::vector<std::string> m_input_names;
    std::vector<std::vector<int64_t>> m_input_shapes;
    std::vector<ONNXTensorElementDataType> m_input_types;
    std::vector<std::string> m_output_names;
};

} // namespace ppcpp
