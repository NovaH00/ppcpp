#pragma once

#include <onnxruntime_cxx_api.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ppcpp/config/model_config.hpp>
#include <opencv2/core.hpp>

namespace ppcpp {

/**
 * Non-owning description of a single float32 ONNX tensor input.
 *
 * `data` must stay valid for the duration of the `ONNXSession::run` call that
 * consumes it. Construction validates metadata, shape dimensions and
 * overflow-safe element count once so `run()` can trust the invariants.
 */
struct TensorInput {
    const float* data;          // Pointer to contiguous float32 data.
    std::size_t size;           // Number of elements (matches `shape`).
    std::vector<int64_t> shape; // Tensor shape (all dimensions > 0).
    std::string name;           // ONNX model input name.

    /**
     * Constructs a validated tensor input.
     *
     * Args:
     *     data: Pointer to contiguous float32 buffer; must not be null.
     *     shape: Tensor shape; all dimensions must be positive.
     *     name: ONNX input name; must not be empty.
     *
     * Throws:
     *     std::invalid_argument: If any argument is invalid.
     *     std::overflow_error: If the element count overflows size_t.
     */
    TensorInput(
        const float* data,
        std::vector<int64_t> shape,
        std::string name
    );

    /**
     * Returns the number of elements in the tensor.
     *
     * Returns:
     *     Element count.
     */
    [[nodiscard]]
    std::size_t element_count() const noexcept {
        return size;
    }
};

/**
 * Builds a TensorInput from a continuous CV_32FC1 cv::Mat.
 *
 * A cv::Mat has depth >= 2, so its shape mirrors `mat.size[i]`.
 *
 * Args:
 *     mat: Source matrix; must be non-empty, CV_32F and continuous.
 *     name: ONNX model input name.
 *
 * Returns:
 *     Validated TensorInput view into `mat`.
 *
 * Throws:
 *     std::invalid_argument: If `mat` is empty, not CV_32F, or not
 *         continuous; or if `name` is empty.
 */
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

/**
 * Builds a TensorInput from a cv::Mat using an explicit shape.
 *
 * Useful for expressing a 1-D tensor `[N]` or inserting/dropping singleton
 * dimensions. The product of `shape` must equal `mat.total()`.
 *
 * Args:
 *     mat: Source matrix; must be non-empty, CV_32F and continuous.
 *     name: ONNX model input name.
 *     shape: Explicit tensor shape whose element count matches `mat`.
 *
 * Returns:
 *     Validated TensorInput view into `mat`.
 *
 * Throws:
 *     std::invalid_argument: If `mat` or `shape` is invalid or the element
 *         counts do not match.
 */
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

/**
 * RAII wrapper around an ONNX Runtime inference session.
 *
 * The session owns its ONNX session and memory info and shares a process-wide
 * `Ort::Env`. Copies are disabled; moves are supported. The class does not
 * store per-run state, so a single instance may be used for repeated `run()`
 * calls (ONNX Runtime's `Session::Run` is thread-safe).
 */
class ONNXSession {
public:
    /**
     * Loads an ONNX model and prepares an inference session.
     *
     * Args:
     *     model_path: Path to the `.onnx` model file; must not be empty.
     *     config: Session/runtime configuration.
     *
     * Throws:
     *     std::invalid_argument: If `model_path` or `config` is invalid.
     *     std::runtime_error: If the ONNX model cannot be loaded.
     */
    explicit ONNXSession(
        const std::string& model_path,
        const ModelConfig& config = {}
    );

    /**
     * Runs inference for the given inputs.
     *
     * Validates input names, duplicates, element types (only float32 inputs are
     * supported) and shapes against the loaded model metadata before invoking
     * ONNX Runtime.
     *
     * Args:
     *     inputs: One or more input tensors; must not be empty.
     *     output_names: Requested output names. If empty, all model outputs
     *         are returned in the model's declaration order.
     *
     * Returns:
     *     Output tensors corresponding to `output_names` (or all outputs).
     *
     * Throws:
     *     std::invalid_argument: If inputs/outputs are empty, unknown,
     *         duplicated, or have mismatched type/shape.
     *     std::overflow_error: If an input tensor shape overflows size_t.
     *     std::runtime_error: If ONNX Runtime fails to run the model.
     */
    [[nodiscard]]
    std::vector<Ort::Value> run(
        const std::vector<TensorInput>& inputs,
        const std::vector<std::string>& output_names = {}
    );

    /**
     * Returns the number of model inputs.
     *
     * Returns:
     *     Number of model inputs.
     */
    [[nodiscard]]
    std::size_t input_count() const noexcept {
        return m_input_names.size();
    }

    /**
     * Returns the number of model outputs.
     *
     * Returns:
     *     Number of model outputs.
     */
    [[nodiscard]]
    std::size_t output_count() const noexcept {
        return m_output_names.size();
    }

    /**
     * Returns the model input names in declaration order.
     *
     * Returns:
     *     Model input names.
     */
    [[nodiscard]]
    const std::vector<std::string>& input_names() const noexcept {
        return m_input_names;
    }

    /**
     * Returns the model output names in declaration order.
     *
     * Returns:
     *     Model output names.
     */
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
