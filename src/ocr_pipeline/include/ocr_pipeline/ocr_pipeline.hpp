#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include <text_detection/text_detection.hpp>
#include <text_recognition/text_recognition.hpp>

namespace ppcpp {

/** One detected and recognized text region. */
struct OcrLine {
    DetectedTextBox box;                 // Quad in original image coordinates.
    std::string text;                    // Recognized text.
    std::vector<RecognizedToken> tokens; // Recognition token details.
    float detection_confidence;          // Box score from the detector.
    float recognition_confidence;        // Mean confidence from the recognizer.
};

/** OCR output for one image. */
struct OcrResult {
    std::vector<OcrLine> lines; // Lines in reading order (top-to-bottom, left-to-right).
};

/** Options controlling crop filtering and result ordering. */
struct OcrPipelineConfig {
    float sort_y_tolerance = 4.0f;          // Y tolerance (pixels) for grouping lines into rows.
    bool keep_empty_text = false;           // Keep lines whose recognized text is empty.
    float min_detection_confidence = 0.0f;  // Drop boxes below this detection confidence.
    float min_recognition_confidence = 0.0f; // Drop lines below this recognition confidence.
};

/**
 * Orchestrates text detection, perspective cropping and text recognition.
 *
 * The pipeline owns the detector and recognizer models and returns combined
 * OCR results preserving the original-image box coordinates.
 */
class OcrPipeline {
public:
    /**
     * Constructs an OCR pipeline owning the given models.
     *
     * Args:
     *     detector: Text detection model; must not be null.
     *     recognizer: Text recognition model; must not be null.
     *     config: Pipeline ordering/filtering configuration.
     *
     * Throws:
     *     std::invalid_argument: If a model is null or the config is invalid.
     */
    OcrPipeline(
        std::unique_ptr<TextDetection> detector,
        std::unique_ptr<TextRecognition> recognizer,
        OcrPipelineConfig config = {}
    );

    OcrPipeline(OcrPipeline&&) noexcept = default;
    OcrPipeline& operator=(OcrPipeline&&) noexcept = default;
    OcrPipeline(const OcrPipeline&) = delete;
    OcrPipeline& operator=(const OcrPipeline&) = delete;

    /**
     * Runs detection, cropping and recognition on one image.
     *
     * Args:
     *     image: Input BGR image.
     *
     * Returns:
     *     Combined OCR result with boxes in original image coordinates.
     *
     * Throws:
     *     std::invalid_argument: If the image is empty.
     */
    [[nodiscard]]
    OcrResult predict(const cv::Mat& image) const;

    /**
     * Runs detection, cropping and recognition on a batch of images.
     *
     * Args:
     *     images: Input BGR images.
     *
     * Returns:
     *     One OcrResult per input image, in input order.
     *
     * Throws:
     *     std::invalid_argument: If any image is empty.
     */
    [[nodiscard]]
    std::vector<OcrResult> predict(
        const std::vector<cv::Mat>& images
    ) const;

    /**
     * Runs the pipeline on an image loaded from disk.
     *
     * Args:
     *     image_path: Path to a readable image file.
     *
     * Returns:
     *     Combined OCR result with boxes in original image coordinates.
     *
     * Throws:
     *     std::invalid_argument: If the image cannot be read.
     */
    [[nodiscard]]
    OcrResult predict(const std::string& image_path) const;

    /**
     * Runs the pipeline on images loaded from disk.
     *
     * Args:
     *     image_paths: Paths to readable image files.
     *
     * Returns:
     *     One OcrResult per path, in input order.
     *
     * Throws:
     *     std::invalid_argument: If any image cannot be read.
     */
    [[nodiscard]]
    std::vector<OcrResult> predict(
        const std::vector<std::string>& image_paths
    ) const;

    /**
     * Returns the active pipeline configuration.
     *
     * Returns:
     *     Pipeline configuration.
     */
    [[nodiscard]]
    const OcrPipelineConfig& config() const noexcept {
        return m_config;
    }

private:
    std::unique_ptr<TextDetection> m_detector;
    std::unique_ptr<TextRecognition> m_recognizer;
    OcrPipelineConfig m_config;
};

} // namespace ppcpp
