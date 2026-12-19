#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>
#include <preprocessor/pp_ocrv6.hpp>
#include <text_recognition/pp_ocrv6.hpp>
#include <utils/onnx_tensor.hpp>

using std::vector;
using std::string;
using cv::Mat;

using Self = PPOCRv6TextRecognition;

namespace {

constexpr string get_model_dir(PPOCRv6Variant variant) {
    auto base = string(PPCPP_DATA_DIR) + "/models";

    switch (variant) {
        case PPOCRv6Variant::MEDIUM:
            return base + "/PP-OCRv6_medium_rec_onnx";

        case PPOCRv6Variant::SMALL:
            return base + "/PP-OCRv6_small_rec_onnx";

        case PPOCRv6Variant::TINY:
            return base + "/PP-OCRv6_tiny_rec_onnx";
    }

    std::unreachable();
}

constexpr string get_model_path(PPOCRv6Variant variant) {
    return get_model_dir(variant) + "/inference.onnx";
}

constexpr string get_model_config_path(PPOCRv6Variant variant) {
    return get_model_dir(variant) + "/inference.yml";
}

} // namespace

Self::PPOCRv6TextRecognition(PPOCRv6Variant variant):
    m_env(ORT_LOGGING_LEVEL_WARNING, "PPOCRv6TextRecognition"),
    m_options(),
    m_session(m_env, get_model_path(variant).c_str(), m_options)
{
    // ID 0 is the CTC blank token, added by CTCLabelDecode.add_special_char().
    // The label text itself doesn't matter because ID 0 is dropped during decode.
    m_charset.push_back("[BLANK]");

    YAML::Node file = YAML::LoadFile(get_model_config_path(variant));
    YAML::Node post = file["PostProcess"];

    if (post["name"].as<string>() != "CTCLabelDecode") {
        throw std::runtime_error("Unsupported postprocess");
    }

    auto characters = post["character_dict"].as<std::vector<std::string>>();

    m_charset.insert(
        m_charset.end(),
        characters.begin(),
        characters.end()
    );

    // PaddleX appends space when use_space_char is true (the default).
    // PP-OCRv6 inference.yml omits this field, so the default applies.
    bool use_space_char = post["use_space_char"]
        ? post["use_space_char"].as<bool>()
        : true;

    if (use_space_char) {
        m_charset.push_back(" ");
    }

    m_label_to_id.clear();
    m_label_to_id.reserve(m_charset.size());

    for (int i = 0; i < static_cast<int>(m_charset.size()); ++i) {
        m_label_to_id.emplace(m_charset[i], i);
    }
}

Self::PPOCRv6TextRecognition(const string& model_path):
    m_env(ORT_LOGGING_LEVEL_WARNING, "PPOCRv6TextRecognition"),
    m_options(),
    m_session(m_env, model_path.c_str(), m_options)
{}

const string& Self::id_to_label(int id) const {
    if (id < 0 || id >= static_cast<int>(m_charset.size())) {
        throw std::out_of_range(
            "id_to_label: id out of range: " + std::to_string(id)
        );
    }
    return m_charset[static_cast<size_t>(id)];
}

int Self::label_to_id(const string& label) const {
   auto it = m_label_to_id.find(label);
   if (it == m_label_to_id.end()) {
       throw std::invalid_argument(
           "label_to_id: unknown label: " + label
       );
   }
   return it->second;
}

vector<RecognitionResult> Self::predict(const vector<Mat>& images) {
    Mat chw = m_preprocessor.preprocess(images);

    auto input_tensor = utils::make_tensor(chw);

    const char* input_names[] = {"x"};
    const char* output_names[] = {"fetch_name_0"};

    auto outputs = m_session.Run(
        Ort::RunOptions(nullptr),
        input_names,
        &input_tensor,
        1,
        output_names,
        1
    );

    Ort::Value& output = outputs[0];

    auto info = output.GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();

    if (shape.size() != 3) {
        throw std::runtime_error("Expected output shape [N, T, V]");
    }

    const int64_t N = shape[0];
    const int64_t T = shape[1];
    const int64_t V = shape[2];
    if (V != static_cast<int64_t>(m_charset.size())) {
        throw std::runtime_error(
            "Output vocab size mismatch: model has " + std::to_string(V) +
            ", charset has " + std::to_string(m_charset.size())
        );
    }

    if (N != static_cast<int64_t>(images.size())) {
        throw std::runtime_error("Batch size mismatch");
    }

    const float* data = output.GetTensorData<float>();
    std::vector<RecognitionResult> results;
    results.reserve(static_cast<size_t>(N));

    for (int64_t n = 0; n < N; ++n) {
        std::string text;
        double score_sum = 0.0;
        int64_t kept = 0;
        int prev_id = -1;

        for (int64_t t = 0; t < T; ++t) {
            const float* row = data + (n * T + t) * V;

            int best_id = 0;
            float best_prob = row[0];

            for (int64_t v = 1; v < V; ++v) {
                if (row[v] > best_prob) {
                    best_prob = row[v];
                    best_id = static_cast<int>(v);
                }
            }

            // CTC greedy decoding:
            // 1. Ignore blank token (id 0).
            // 2. Collapse consecutive duplicate IDs.
            if (best_id != 0 && best_id != prev_id) {
                text += id_to_label(best_id);
                score_sum += best_prob;
                ++kept;
            }

            prev_id = best_id;
        }

        const float score = kept > 0
            ? static_cast<float>(score_sum / kept)
            : 0.0f;

        results.push_back({std::move(text), score});
    }

    return results;
}

RecognitionResult Self::predict(const cv::Mat& image) {
    return predict(vector<Mat>{image}).front();
}

RecognitionResult Self::predict(const std::string& image_path) {
    return predict(cv::imread(image_path));
}

vector<RecognitionResult> Self::predict(
    const vector<string>& image_paths
) {
    vector<Mat> images;
    for (auto path: image_paths) {
        images.push_back(cv::imread(path));
    }

    return predict(images);
}
