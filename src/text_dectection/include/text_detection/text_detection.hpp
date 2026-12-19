#pragma once

#include <vector>
#include <string>
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

namespace ppcpp {

using std::vector;
using std::string;
using cv::Mat;

struct RecognizedToken {
    string token;
    int token_id;
    float confidence;
};

struct RecognitionResult {
    string text; // Concatenation of all recognized tokens.
    vector<RecognizedToken> tokens;
    float average_confidence;
};

class TextRecognition {
public:
    virtual ~TextRecognition() = default;

    virtual vector<RecognitionResult> predict(
        const vector<Mat>& images
    ) = 0;

    virtual RecognitionResult predict(
        const Mat& image
    ) = 0;

    virtual vector<RecognitionResult> predict(
        const vector<string>& image_paths
    ) = 0;

    virtual RecognitionResult predict(
        const string& image_path
    ) = 0;
};

} // namespace ppcpp
