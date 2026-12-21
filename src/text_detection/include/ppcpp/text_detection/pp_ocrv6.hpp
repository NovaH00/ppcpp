#pragma once

#include <vector>
#include <string>
#include <opencv2/core.hpp>

#include <ppcpp/config/model_config.hpp>
#include <ppcpp/onnx_session/onnx_session.hpp>
#include "text_detection.hpp"


namespace ppcpp {

/** Model size variants for PP-OCRv6 text detection. */
enum class PPOCRv6TDVariant {
    MEDIUM, // Medium model.
    SMALL,  // Small model.
    TINY    // Tiny model.
};

/** Detection preprocessing and DB postprocessing parameters. */
struct DetectionConfig {
    // DBPostProcess parameters (box_thresh is overridden from inference.yml).
    double thresh = 0.2;       // Probability threshold for text pixels.
    double box_thresh = 0.45;  // Minimum average box score.
    double unclip_ratio = 1.4; // Polygon expansion factor.
    int max_candidates = 3000; // Maximum contours to process.
    int min_size = 3;          // Minimum box side length in pixels.
    bool use_dilation = false; // Whether to dilate the binary map.

    // DetResizeForTest defaults for PP-OCRv6 detection.
    int limit_side_len = 960;  // Longest-side resize limit.
    int max_side_limit = 4000; // Maximum resized side length.

    // NormalizeImage parameters; applied in BGR channel order.
    double mean[3] = {0.485, 0.456, 0.406}; // Per-channel BGR means.
    double std[3] = {0.229, 0.224, 0.225};  // Per-channel BGR standard deviations.
    double scale = 1.0 / 255.0;             // Pixel scale factor.
};

/** Geometry information captured while resizing an image. */
struct DetectionResizeInfo {
    int src_h = 0;     // Original image height.
    int src_w = 0;     // Original image width.
    int resized_h = 0; // Resized/padded height (multiple of 32).
    int resized_w = 0; // Resized/padded width (multiple of 32).
};

/** Preprocessed detection input and its resize metadata. */
struct DetectionInput {
    cv::Mat blob;               // CV_32F, shape (1, 3, resized_h, resized_w).
    DetectionResizeInfo resize; // Geometry metadata for postprocessing.
};

/**
 * Preprocessor for PP-OCRv6 text detection inputs.
 *
 * Applies PaddleX-compatible resize (limit longest side to 960, cap at 4000,
 * round to multiples of 32), BGR ImageNet normalization and HWC-to-CHW
 * conversion for a single image.
 */
class PPOCRv6DetectionPreprocessor {
public:
    /**
     * Constructs the preprocessor with the given parameters.
     *
     * Args:
     *     config: Detection preprocessing/postprocessing configuration.
     */
    explicit PPOCRv6DetectionPreprocessor(DetectionConfig config = {});

    /**
     * Preprocesses a single 8-bit BGR image.
     *
     * Args:
     *     image: Input image (1, 3, or 4 channels, 8-bit).
     *
     * Returns:
     *     Preprocessed blob and resize metadata.
     *
     * Throws:
     *     std::invalid_argument: If the image is empty, unsupported depth,
     *         or unsupported channel count.
     */
    [[nodiscard]]
    DetectionInput preprocess(const cv::Mat& image) const;

    /**
     * Returns the active detection configuration.
     *
     * Returns:
     *     Detection configuration.
     */
    [[nodiscard]]
    const DetectionConfig& config() const noexcept {
        return m_config;
    }

private:
    DetectionConfig m_config;
};

/**
 * PP-OCRv6 text detection model using ONNX Runtime.
 *
 * Loads `data/models/PP-OCRv6_<size>_det_onnx/`, runs the DB detection model
 * and converts probability maps into text boxes in original image coordinates.
 */
class PPOCRv6TextDetection: public TextDetection {
public:
    /**
     * Constructs a PP-OCRv6 text detection model.
     *
     * Args:
     *     variant: Model size variant.
     *     config: ONNX session configuration.
     *
     * Throws:
     *     std::invalid_argument: If model config values are invalid.
     *     std::runtime_error: If the model or metadata cannot be loaded.
     */
    PPOCRv6TextDetection(
        PPOCRv6TDVariant variant = PPOCRv6TDVariant::MEDIUM,
        ModelConfig config = {}
    );
    ~PPOCRv6TextDetection() override = default;

    PPOCRv6TextDetection(PPOCRv6TextDetection&&) noexcept = default;
    PPOCRv6TextDetection& operator=(PPOCRv6TextDetection&&) noexcept = default;
    PPOCRv6TextDetection(const PPOCRv6TextDetection&) = delete;
    PPOCRv6TextDetection& operator=(const PPOCRv6TextDetection&) = delete;

    using TextDetection::predict;

    DetectionResult predict(
        const Mat& image
    ) override;

    vector<DetectionResult> predict(
        const vector<Mat>& images
    ) override;

    DetectionResult predict(
        const string& image_path
    ) override;

    vector<DetectionResult> predict(
        const vector<string>& image_paths
    ) override;

private:
    ONNXSession m_session;
    PPOCRv6DetectionPreprocessor m_preprocessor;
};

} // namespace ppcpp
