#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <onnxruntime_cxx_api.h>
#include <preprocessor/pp_ocrv6.hpp>
#include "text_recognition.hpp"

using std::vector;
using std::string;
using std::unordered_map;
using Ort::MemoryInfo;


enum PPOCRv6Variant {
    MEDIUM,
    SMALL,
    TINY
};

class PPOCRv6TextRecognition: public TextRecognition {
public:
    PPOCRv6TextRecognition(const std::string& model_path);
    PPOCRv6TextRecognition(
        PPOCRv6Variant variant = PPOCRv6Variant::MEDIUM
    );
    ~PPOCRv6TextRecognition() = default;

    RecognitionResult predict(const Mat& image) override;

    vector<RecognitionResult> predict(
        const vector<Mat>& images
    ) override;

    RecognitionResult predict(const string& image_path) override;

    vector<RecognitionResult> predict(
        const vector<string>& image_paths
    ) override;

    const std::string& id_to_label(int id) const;
    int label_to_id(const std::string& label) const;

private:
    PPOCRv6Preprocessor m_preprocessor{};
    Ort::Env m_env;
    Ort::SessionOptions m_options;
    Ort::Session m_session;

    vector<string> m_charset;
    unordered_map<string, int> m_label_to_id;
};
