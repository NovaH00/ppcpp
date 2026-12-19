#pragma once

#include <vector>
#include <opencv2/core.hpp>
#include "preprocessor.hpp"

namespace ppcpp {

class PPOCRv6Preprocessor: public Preprocessor {
public:
    PPOCRv6Preprocessor() = default;
    ~PPOCRv6Preprocessor() override = default;

    cv::Mat preprocess(const std::vector<cv::Mat>& images) override;
    cv::Mat preprocess(const cv::Mat& image) override;

private:
    cv::Mat resize_norm_img(const cv::Mat& image);
    cv::Mat to_batch(const std::vector<cv::Mat>& imgs);

    static constexpr int imgH = 48;
    static constexpr int max_imgW = 3200;
};

} // namespace ppcpp
