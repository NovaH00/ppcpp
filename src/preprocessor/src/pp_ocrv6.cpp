#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <preprocessor/pp_ocrv6.hpp>

namespace ppcpp {

using Self = PPOCRv6Preprocessor;

cv::Mat Self::resize_norm_img(const cv::Mat& image) {
    CV_Assert(!image.empty() && image.channels() == 3);

    int h = image.rows;
    int w = image.cols;

    // 1. Target width
    float max_wh_ratio = std::max(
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

    // 3. Cast to float32 (values still 0–255, BGR order)
    hwc.convertTo(hwc, CV_32F);

    // 4+5 fused: HWC -> CHW + normalize to [-1, 1], zero-padded to (3, 48, imgW)
    int outSizes[] = {3, imgH, imgW};
    cv::Mat out = cv::Mat::zeros(3, outSizes, CV_32F);
    CV_Assert(out.isContinuous());

    const int outPlane = imgH * imgW;
    float* dst = out.ptr<float>();

    for (int y = 0; y < imgH; ++y) {
        const cv::Vec3f* src = hwc.ptr<cv::Vec3f>(y);
        for (int x = 0; x < resized_w; ++x) {
            const cv::Vec3f& p = src[x];
            int base = y * imgW + x;
            dst[0 * outPlane + base] = (p[0] / 255.0f - 0.5f) / 0.5f;
            dst[1 * outPlane + base] = (p[1] / 255.0f - 0.5f) / 0.5f;
            dst[2 * outPlane + base] = (p[2] / 255.0f - 0.5f) / 0.5f;
        }
    }

    return out;  // shape (3, 48, imgW), continuous, right-padded with 0.0
}

cv::Mat Self::to_batch(const std::vector<cv::Mat>& imgs) {
    CV_Assert(!imgs.empty());

    int max_w = 0;
    for (const auto& img : imgs) {
        CV_Assert(img.dims == 3 && img.isContinuous());
        CV_Assert(img.type() == CV_32F);
        CV_Assert(img.size[0] == 3 && img.size[1] == imgH);
        max_w = std::max(max_w, img.size[2]);
    }

    // Batch + pad to uniform width -> (N, 3, 48, max_w)
    const int N = static_cast<int>(imgs.size());
    int batchSizes[] = {N, 3, imgH, max_w};
    cv::Mat batch = cv::Mat::zeros(4, batchSizes, CV_32F);
    CV_Assert(batch.isContinuous());

    const int plane_img = 3 * imgH * max_w;
    const int plane_c = imgH * max_w;
    float* bdst = batch.ptr<float>();

    for (int i = 0; i < N; ++i) {
        const cv::Mat& src = imgs[i];
        const int w = src.size[2];
        const float* sdata = src.ptr<float>();
        const int src_plane = imgH * w;

        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < imgH; ++y) {
                std::memcpy(
                    bdst + i * plane_img + c * plane_c + y * max_w,
                    sdata + c * src_plane + y * w,
                    static_cast<size_t>(w) * sizeof(float)
                );
            }
        }
    }

    return batch;  // shape (N, 3, 48, max_w), continuous float32, right-padded with 0.0
}

cv::Mat Self::preprocess(const std::vector<cv::Mat>& images) {
    CV_Assert(!images.empty());

    std::vector<cv::Mat> normed;
    normed.reserve(images.size());
    for (const auto& img : images) {
        normed.push_back(resize_norm_img(img));
    }

    return to_batch(normed);
}

cv::Mat Self::preprocess(const cv::Mat& image) {
    return preprocess(std::vector<cv::Mat>{image});
}

} // namespace ppcpp
