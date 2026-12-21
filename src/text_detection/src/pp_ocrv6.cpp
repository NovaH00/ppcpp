#include <ppcpp/text_detection/pp_ocrv6.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <yaml-cpp/yaml.h>
#include <ppcpp/config/data_path.hpp>

#include "db_postprocess.hpp"

namespace ppcpp {

namespace {

std::string get_model_dir(PPOCRv6TDVariant variant) {
    const std::string base = (data_dir() / "models").string();

    switch (variant) {
        case PPOCRv6TDVariant::MEDIUM:
            return base + "/PP-OCRv6_medium_det_onnx";

        case PPOCRv6TDVariant::SMALL:
            return base + "/PP-OCRv6_small_det_onnx";

        case PPOCRv6TDVariant::TINY:
            return base + "/PP-OCRv6_tiny_det_onnx";
    }

    throw std::invalid_argument("Invalid PP-OCRv6 detection variant");
}

std::string get_model_path(PPOCRv6TDVariant variant) {
    return get_model_dir(variant) + "/inference.onnx";
}

std::string get_model_config_path(PPOCRv6TDVariant variant) {
    return get_model_dir(variant) + "/inference.yml";
}

cv::Mat image_view_to_mat(const ImageView& image) {
    return cv::Mat(
        image.height(),
        image.width(),
        CV_8UC3,
        const_cast<std::uint8_t*>(image.data()),
        static_cast<std::size_t>(image.stride_bytes())
    );
}

DetectionConfig load_detection_config(const std::string& path) {
    DetectionConfig config;

    const YAML::Node file = YAML::LoadFile(path);
    const YAML::Node post = file["PostProcess"];

    if (!post) {
        throw std::runtime_error(
            "Detection model config is missing PostProcess section: " + path
        );
    }

    if (post["name"] && post["name"].as<std::string>() != "DBPostProcess") {
        throw std::runtime_error("Unsupported detection postprocess");
    }

    if (post["thresh"]) {
        config.thresh = post["thresh"].as<double>();
    }

    if (post["box_thresh"]) {
        config.box_thresh = post["box_thresh"].as<double>();
    }

    if (post["unclip_ratio"]) {
        config.unclip_ratio = post["unclip_ratio"].as<double>();
    }

    if (post["max_candidates"]) {
        config.max_candidates = post["max_candidates"].as<int>();
    }

    if (const YAML::Node pre = file["PreProcess"];
        pre && pre["transform_ops"]) {
        for (const auto& op : pre["transform_ops"]) {
            if (!op["NormalizeImage"]) {
                continue;
            }

            const YAML::Node norm = op["NormalizeImage"];

            if (norm["scale"]) {
                // Some PaddleX configs express scale as a fraction string
                // such as "1./255.", so fall back to the default when it
                // cannot be parsed as a plain number.
                try {
                    config.scale = norm["scale"].as<double>();
                } catch (const YAML::Exception&) {
                    // Keep default scale = 1 / 255.
                }
            }

            if (norm["mean"]) {
                const auto mean = norm["mean"].as<std::vector<double>>();
                if (mean.size() != 3) {
                    throw std::runtime_error(
                        "NormalizeImage.mean must have 3 values"
                    );
                }
                for (std::size_t i = 0; i < 3; ++i) {
                    config.mean[i] = mean[i];
                }
            }

            if (norm["std"]) {
                const auto std_values = norm["std"].as<std::vector<double>>();
                if (std_values.size() != 3) {
                    throw std::runtime_error(
                        "NormalizeImage.std must have 3 values"
                    );
                }
                for (std::size_t i = 0; i < 3; ++i) {
                    config.std[i] = std_values[i];
                }
            }
        }
    }

    for (int i = 0; i < 3; ++i) {
        if (config.std[i] == 0.0) {
            throw std::runtime_error("NormalizeImage.std values must be non-zero");
        }
    }

    return config;
}

} // namespace

// ------------------------------------------------------------
// Preprocessor
// ------------------------------------------------------------

PPOCRv6DetectionPreprocessor::PPOCRv6DetectionPreprocessor(
    DetectionConfig config
)
    : m_config(config) {
}

DetectionInput PPOCRv6DetectionPreprocessor::preprocess(
    const cv::Mat& image
) const {
    if (image.empty()) {
        throw std::invalid_argument("Input image is empty");
    }

    cv::Mat bgr;

    if (image.depth() != CV_8U) {
        throw std::invalid_argument(
            "Detection input image must be an 8-bit image"
        );
    }

    if (image.channels() == 3) {
        bgr = image;
    } else if (image.channels() == 4) {
        cv::cvtColor(image, bgr, cv::COLOR_BGRA2BGR);
    } else if (image.channels() == 1) {
        cv::cvtColor(image, bgr, cv::COLOR_GRAY2BGR);
    } else {
        throw std::invalid_argument(
            "Detection input image must have 1, 3 or 4 channels"
        );
    }

    const int src_h = image.rows;
    const int src_w = image.cols;

    int h = src_h;
    int w = src_w;

    // Very small images are zero-padded to at most 32x32 before resizing.
    if (h + w < 64) {
        const int padded_h = std::max(32, h);
        const int padded_w = std::max(32, w);

        cv::Mat padded;
        cv::copyMakeBorder(
            bgr,
            padded,
            0,
            padded_h - h,
            0,
            padded_w - w,
            cv::BORDER_CONSTANT,
            cv::Scalar(0, 0, 0)
        );
        bgr = padded;
        h = padded_h;
        w = padded_w;
    }

    const int max_side = std::max(h, w);

    double ratio = 1.0;
    if (max_side > m_config.limit_side_len) {
        ratio = static_cast<double>(m_config.limit_side_len) /
                static_cast<double>(max_side);
    }

    int resize_h = static_cast<int>(h * ratio);
    int resize_w = static_cast<int>(w * ratio);

    if (std::max(resize_h, resize_w) > m_config.max_side_limit) {
        const double cap_ratio =
            static_cast<double>(m_config.max_side_limit) /
            static_cast<double>(std::max(resize_h, resize_w));
        resize_h = static_cast<int>(resize_h * cap_ratio);
        resize_w = static_cast<int>(resize_w * cap_ratio);
    }

    // Python-style round-to-nearest-even for dimension parity with PaddleX.
    resize_h = std::max(
        static_cast<int>(std::nearbyint(resize_h / 32.0)) * 32,
        32
    );
    resize_w = std::max(
        static_cast<int>(std::nearbyint(resize_w / 32.0)) * 32,
        32
    );

    cv::Mat resized;
    if (resize_h != h || resize_w != w) {
        cv::resize(
            bgr,
            resized,
            cv::Size(resize_w, resize_h),
            0.0,
            0.0,
            cv::INTER_LINEAR
        );
    } else {
        resized = bgr;
    }

    // HWC BGR uint8 -> CHW float32 normalized with ImageNet mean/std in BGR
    // channel order (matching PaddleX).
    int sizes[] = {1, 3, resize_h, resize_w};
    cv::Mat blob(4, sizes, CV_32F);

    double alpha[3];
    double beta[3];
    for (int c = 0; c < 3; ++c) {
        alpha[c] = m_config.scale / m_config.std[c];
        beta[c] = -m_config.mean[c] / m_config.std[c];
    }

    const std::size_t plane = static_cast<std::size_t>(resize_h) *
                              static_cast<std::size_t>(resize_w);
    float* dst = blob.ptr<float>();

    for (int y = 0; y < resize_h; ++y) {
        const cv::Vec3b* row = resized.ptr<cv::Vec3b>(y);

        for (int x = 0; x < resize_w; ++x) {
            const std::size_t offset =
                static_cast<std::size_t>(y) *
                static_cast<std::size_t>(resize_w) +
                static_cast<std::size_t>(x);

            // cv::Vec3b is BGR: channel 0 = B, 1 = G, 2 = R.
            for (int c = 0; c < 3; ++c) {
                dst[static_cast<std::size_t>(c) * plane + offset] =
                    static_cast<float>(row[x][c] * alpha[c] + beta[c]);
            }
        }
    }

    return DetectionInput{
        std::move(blob),
        DetectionResizeInfo{src_h, src_w, resize_h, resize_w}
    };
}

// ------------------------------------------------------------
// Text detection
// ------------------------------------------------------------

PPOCRv6TextDetection::PPOCRv6TextDetection(
    PPOCRv6TDVariant variant,
    ModelConfig config
)
    : m_session(get_model_path(variant), config),
      m_preprocessor(load_detection_config(get_model_config_path(variant))) {
}

DetectionResult PPOCRv6TextDetection::predict(const cv::Mat& image) {
    const DetectionInput input = m_preprocessor.preprocess(image);
    const TensorInput tensor = make_tensor_input(input.blob, "x");

    std::vector<Ort::Value> outputs = m_session.run({tensor});

    if (outputs.empty()) {
        throw std::runtime_error("Detection model returned no outputs");
    }

    Ort::Value& output = outputs[0];
    const auto info = output.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();

    if (shape.size() != 4 || shape[0] != 1 || shape[1] != 1) {
        throw std::runtime_error(
            "Expected detection output shape [1, 1, H, W]"
        );
    }

    const int map_h = static_cast<int>(shape[2]);
    const int map_w = static_cast<int>(shape[3]);

    if (map_h <= 0 || map_w <= 0) {
        throw std::runtime_error("Invalid detection output dimensions");
    }

    const float* data = output.GetTensorData<float>();

    DetectionResult result;
    result.text_boxes = db_postprocess(
        data,
        map_h,
        map_w,
        m_preprocessor.config(),
        input.resize.src_h,
        input.resize.src_w
    );

    return result;
}

std::vector<DetectionResult> PPOCRv6TextDetection::predict(
    const std::vector<cv::Mat>& images
) {
    std::vector<DetectionResult> results;
    results.reserve(images.size());

    for (const cv::Mat& image : images) {
        results.push_back(predict(image));
    }

    return results;
}

DetectionResult PPOCRv6TextDetection::predict(
    const std::string& image_path
) {
    cv::Mat image = cv::imread(image_path);

    if (image.empty()) {
        throw std::invalid_argument("Failed to read image: " + image_path);
    }

    return predict(image);
}

std::vector<DetectionResult> PPOCRv6TextDetection::predict(
    const std::vector<std::string>& image_paths
) {
    std::vector<DetectionResult> results;
    results.reserve(image_paths.size());

    for (const std::string& image_path : image_paths) {
        results.push_back(predict(image_path));
    }

    return results;
}

// ------------------------------------------------------------
// TextDetection convenience overloads
// ------------------------------------------------------------

DetectionResult TextDetection::predict(const ImageView& image) {
    return predict(image_view_to_mat(image));
}

vector<DetectionResult> TextDetection::predict(
    const vector<ImageView>& images
) {
    vector<DetectionResult> results;
    results.reserve(images.size());

    for (const ImageView& image : images) {
        results.push_back(predict(image));
    }

    return results;
}

} // namespace ppcpp
