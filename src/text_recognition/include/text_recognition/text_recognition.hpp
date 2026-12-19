#pragma once

#include <vector>
#include <string>
#include <opencv2/core.hpp>

using std::vector;
using std::string;
using cv::Mat;


struct RecognitionResult {
    string text;
    float score;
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
