#include <ppcpp/onnx_session/onnx_session.hpp>

#include <limits>
#include <stdexcept>
#include <string>
#include <vector>


namespace {

// ---------------------------------------------------------------------------
// Configuration mapping
// ---------------------------------------------------------------------------

GraphOptimizationLevel to_ort(
    ppcpp::GraphOptimization optimization
) {
    switch (optimization) {
        case ppcpp::GraphOptimization::DISABLED:
            return ORT_DISABLE_ALL;

        case ppcpp::GraphOptimization::BASIC:
            return ORT_ENABLE_BASIC;

        case ppcpp::GraphOptimization::EXTENDED:
            return ORT_ENABLE_EXTENDED;

        case ppcpp::GraphOptimization::ALL:
            return ORT_ENABLE_ALL;
    }

    throw std::invalid_argument("Invalid graph optimization level");
}

ExecutionMode to_ort(
    ppcpp::ExecutionMode mode
) {
    switch (mode) {
        case ppcpp::ExecutionMode::SEQUENTIAL:
            return ORT_SEQUENTIAL;

        case ppcpp::ExecutionMode::PARALLEL:
            return ORT_PARALLEL;
    }

    throw std::invalid_argument("Invalid execution mode");
}

// One process-wide environment shared by all sessions (ORT recommends this
// over creating an Ort::Env per session).
Ort::Env& shared_environment() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ppcpp");
    return env;
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

// Calculate the number of elements represented by a tensor shape.
std::size_t calculate_tensor_size(
    const std::vector<int64_t>& shape
) {
    if (shape.empty()) {
        throw std::invalid_argument("Tensor shape cannot be empty");
    }

    std::size_t total = 1;

    for (const int64_t dimension : shape) {
        if (dimension <= 0) {
            throw std::invalid_argument(
                "Tensor dimensions must be positive"
            );
        }

        const auto dim = static_cast<std::size_t>(dimension);

        if (total > std::numeric_limits<std::size_t>::max() / dim) {
            throw std::overflow_error("Tensor size overflow");
        }

        total *= dim;
    }

    return total;
}

std::string shape_to_string(const std::vector<int64_t>& shape) {
    std::string result = "[";

    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0)
            result += ", ";
        result += std::to_string(shape[i]);
    }

    result += "]";
    return result;
}

const std::string& require_model_path(const std::string& model_path) {
    if (model_path.empty())
        throw std::invalid_argument("Model path cannot be empty");

    return model_path;
}

std::size_t find_name(
    const std::vector<std::string>& names,
    const std::string& name
) {
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (names[i] == name)
            return i;
    }

    return names.size(); // not found
}

} // namespace

namespace ppcpp {

// ------------------------------------------------------------
// TensorInput
// ------------------------------------------------------------

TensorInput::TensorInput(
    const float* data,
    std::vector<int64_t> shape,
    std::string name
)
    : data(data),
      size(calculate_tensor_size(shape)),
      shape(std::move(shape)),
      name(std::move(name))
{
    if (this->data == nullptr)
        throw std::invalid_argument("TensorInput data cannot be null");

    if (this->name.empty())
        throw std::invalid_argument("TensorInput name cannot be empty");
}

// ------------------------------------------------------------
// Constructor
// ------------------------------------------------------------

ONNXSession::ONNXSession(
    const std::string& model_path,
    const ModelConfig& config
)
    : m_options(make_options(config)),
      m_session(
          shared_environment(),
          require_model_path(model_path).c_str(),
          m_options
      ),
      m_memory_info(make_memory_info(config))
{
    Ort::AllocatorWithDefaultOptions allocator;

    const std::size_t input_count = m_session.GetInputCount();
    m_input_names.reserve(input_count);
    m_input_shapes.reserve(input_count);
    m_input_types.reserve(input_count);

    for (std::size_t i = 0; i < input_count; ++i) {
        auto name = m_session.GetInputNameAllocated(i, allocator);
        m_input_names.emplace_back(name.get());

        auto type_info = m_session.GetInputTypeInfo(i);
        auto tensor_info = type_info.GetTensorTypeAndShapeInfo();

        m_input_shapes.push_back(tensor_info.GetShape());
        m_input_types.push_back(tensor_info.GetElementType());
    }

    const std::size_t output_count = m_session.GetOutputCount();
    m_output_names.reserve(output_count);

    for (std::size_t i = 0; i < output_count; ++i) {
        auto name = m_session.GetOutputNameAllocated(i, allocator);
        m_output_names.emplace_back(name.get());
    }
}

// ------------------------------------------------------------
// Session options / memory info
// ------------------------------------------------------------

Ort::SessionOptions ONNXSession::make_options(
    const ModelConfig& config
) {
    if (config.intra_op_num_threads <= 0) {
        throw std::invalid_argument(
            "intra_op_num_threads must be positive"
        );
    }

    if (config.inter_op_num_threads <= 0) {
        throw std::invalid_argument(
            "inter_op_num_threads must be positive"
        );
    }

    Ort::SessionOptions options;

    options.SetIntraOpNumThreads(config.intra_op_num_threads);
    options.SetInterOpNumThreads(config.inter_op_num_threads);

    options.SetGraphOptimizationLevel(
        to_ort(config.graph_optimization)
    );

    options.SetExecutionMode(
        to_ort(config.execution_mode)
    );

    if (config.enable_cpu_mem_arena) {
        options.EnableCpuMemArena();
    } else {
        options.DisableCpuMemArena();
    }

    if (config.enable_mem_pattern) {
        options.EnableMemPattern();
    } else {
        options.DisableMemPattern();
    }

    return options;
}

Ort::MemoryInfo ONNXSession::make_memory_info(
    const ModelConfig& config
) {
    return Ort::MemoryInfo::CreateCpu(
        config.enable_cpu_mem_arena ? OrtArenaAllocator
                                   : OrtDeviceAllocator,
        OrtMemTypeDefault
    );
}

// ------------------------------------------------------------
// Inference
// ------------------------------------------------------------

std::vector<Ort::Value> ONNXSession::run(
    const std::vector<TensorInput>& inputs,
    const std::vector<std::string>& output_names
) {
    if (inputs.empty()) {
        throw std::invalid_argument("Inputs cannot be empty");
    }

    // Validate all inputs before creating any ORT objects.
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const TensorInput& input = inputs[i];

        const std::size_t model_index =
            find_name(m_input_names, input.name);

        if (model_index == m_input_names.size()) {
            throw std::invalid_argument(
                "Unknown model input '" + input.name + "'"
            );
        }

        for (std::size_t j = 0; j < i; ++j) {
            if (inputs[j].name == input.name) {
                throw std::invalid_argument(
                    "Duplicate input '" + input.name + "'"
                );
            }
        }

        if (m_input_types[model_index] !=
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw std::invalid_argument(
                "Model input '" + input.name +
                "' expects a non-float32 tensor; only float32 inputs are "
                "supported"
            );
        }

        const auto& expected_shape = m_input_shapes[model_index];

        if (!expected_shape.empty()) {
            if (expected_shape.size() != input.shape.size()) {
                throw std::invalid_argument(
                    "Input '" + input.name + "' rank mismatch: expected " +
                    shape_to_string(expected_shape) + ", got " +
                    shape_to_string(input.shape)
                );
            }

            for (std::size_t d = 0; d < expected_shape.size(); ++d) {
                // Negative dimensions are dynamic and accept any size.
                if (expected_shape[d] >= 0 &&
                    expected_shape[d] != input.shape[d]) {
                    throw std::invalid_argument(
                        "Input '" + input.name + "' shape mismatch: expected " +
                        shape_to_string(expected_shape) + ", got " +
                        shape_to_string(input.shape)
                    );
                }
            }
        }
    }

    // Resolve requested outputs (empty means "all model outputs").
    const std::vector<std::string>* requested_outputs = &output_names;
    std::vector<std::string> all_outputs;

    if (output_names.empty()) {
        if (m_output_names.empty()) {
            throw std::invalid_argument(
                "Model does not declare any outputs"
            );
        }

        all_outputs = m_output_names;
        requested_outputs = &all_outputs;
    } else {
        for (std::size_t i = 0; i < output_names.size(); ++i) {
            const std::string& name = output_names[i];

            if (find_name(m_output_names, name) == m_output_names.size()) {
                throw std::invalid_argument(
                    "Unknown model output '" + name + "'"
                );
            }

            for (std::size_t j = 0; j < i; ++j) {
                if (output_names[j] == name) {
                    throw std::invalid_argument(
                        "Duplicate output '" + name + "'"
                    );
                }
            }
        }
    }

    std::vector<const char*> input_name_ptrs;
    std::vector<Ort::Value> input_tensors;

    input_name_ptrs.reserve(inputs.size());
    input_tensors.reserve(inputs.size());

    for (const TensorInput& input : inputs) {
        input_name_ptrs.push_back(input.name.c_str());

        // ORT's C++ wrapper for 1.32.0 only exposes a non-const T* overload.
        // The buffer is only read by Ort::Session::Run, so casting is safe.
        input_tensors.push_back(
            Ort::Value::CreateTensor<float>(
                m_memory_info,
                const_cast<float*>(input.data),
                input.size,
                input.shape.data(),
                input.shape.size()
            )
        );
    }

    std::vector<const char*> output_name_ptrs;
    output_name_ptrs.reserve(requested_outputs->size());

    for (const std::string& name : *requested_outputs) {
        output_name_ptrs.push_back(name.c_str());
    }

    return m_session.Run(
        Ort::RunOptions{nullptr},
        input_name_ptrs.data(),
        input_tensors.data(),
        input_tensors.size(),
        output_name_ptrs.data(),
        output_name_ptrs.size()
    );
}

} // namespace ppcpp
