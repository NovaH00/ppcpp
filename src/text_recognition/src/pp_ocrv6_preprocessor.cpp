#include <ppcpp/text_recognition/pp_ocrv6.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace ppcpp {

using Self = PPOCRv6Preprocessor;

cv::Mat Self::resize_norm_img(const cv::Mat& image) const {
    if (image.empty()) {
        throw std::invalid_argument("Recognition input image is empty");
    }

    if (image.channels() != 3) {
        throw std::invalid_argument(
            "Recognition input image must be a 3-channel BGR image"
        );
    }

    const int h = image.rows;
    const int w = image.cols;

    // 1. Target width
    const float max_wh_ratio = std::max(
        320.0f / 48.0f,
        static_cast<float>(w) / static_cast<float>(h)
    );
    int imgW = static_cast<int>(48.0f * max_wh_ratio);

    // 2. Resize to height 48
    cv::Mat hwc;
    int resized_w;
    if (imgW > max_imgW) {
        cv::resize(image, hwc, cv::Size(max_imgW, imgH));
        resized_w = max_imgW;
        imgW = max_imgW;
    } else {
        resized_w = static_cast<int>(std::min(
            static_cast<double>(imgW),
            std::ceil(48.0 * (static_cast<float>(w) / static_cast<float>(h)))
        ));
        cv::resize(image, hwc, cv::Size(resized_w, imgH));
    }

    // 3. Cast to float32 (values still 0-255, BGR order)
    hwc.convertTo(hwc, CV_32F);

    // 4+5 fused: HWC -> CHW + normalize to [-1, 1], zero-padded to (1, 3, 48, imgW)
    int outSizes[] = {1, 3, imgH, imgW};
    cv::Mat out = cv::Mat::zeros(4, outSizes, CV_32F);
    if (!out.isContinuous()) {
        throw std::runtime_error("Recognition output Mat must be continuous");
    }

    const int outPlane = imgH * imgW;
    float* dst = out.ptr<float>();

    for (int y = 0; y < imgH; ++y) {
        const cv::Vec3f* src = hwc.ptr<cv::Vec3f>(y);
        for (int x = 0; x < resized_w; ++x) {
            const cv::Vec3f& p = src[x];
            const int base = y * imgW + x;
            dst[0 * outPlane + base] = (p[0] / 255.0f - 0.5f) / 0.5f;
            dst[1 * outPlane + base] = (p[1] / 255.0f - 0.5f) / 0.5f;
            dst[2 * outPlane + base] = (p[2] / 255.0f - 0.5f) / 0.5f;
        }
    }

    return out;  // shape (1, 3, 48, imgW), continuous, right-padded with 0.0
}

cv::Mat Self::preprocess(const cv::Mat& image) const {
    return resize_norm_img(image);
}
} // namespace ppcpp
