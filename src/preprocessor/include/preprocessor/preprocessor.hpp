#pragma once

#include <opencv2/core.hpp>

using std::vector;
using cv::Mat;

class Preprocessor {
public:
    virtual ~Preprocessor() = default;
    virtual Mat preprocess(const vector<Mat>& images) = 0;
    virtual Mat preprocess(const Mat& image) = 0;
};
