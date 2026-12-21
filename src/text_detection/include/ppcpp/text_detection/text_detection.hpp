#pragma once

#include <vector>
#include <string>
#include <opencv2/core.hpp>
#include <ppcpp/image/image_view.hpp>

namespace ppcpp {

using std::vector;
using std::string;
using cv::Mat;

/** A 2D point in image pixel coordinates. */
struct ImagePoint {
    float x; // Horizontal coordinate.
    float y; // Vertical coordinate.
};

/** A detected text box defined by four ordered corners. */
struct DetectedTextBox {
    ImagePoint top_left;     // Top-left corner.
    ImagePoint top_right;    // Top-right corner.
    ImagePoint bottom_left;  // Bottom-left corner.
    ImagePoint bottom_right; // Bottom-right corner.
    float confidence;        // Detection box score.
};

/** Detection output for one image. */
struct DetectionResult {
    vector<DetectedTextBox> text_boxes; // Detected text boxes.
};

/** Abstract interface for text detection models. */
class TextDetection {
public:
    virtual ~TextDetection() = default;

    /**
     * Detects text boxes in a batch of images.
     *
     * Args:
     *     images: Input BGR images.
     *
     * Returns:
     *     One DetectionResult per input image, in input order.
     */
    virtual vector<DetectionResult> predict(
        const vector<Mat>& images
    ) = 0;

    /**
     * Detects text boxes in a single image.
     *
     * Args:
     *     image: Input BGR image.
     *
     * Returns:
     *     Detection result for the image.
     */
    virtual DetectionResult predict(
        const Mat& image
    ) = 0;

    /**
     * Detects text boxes in a single 8-bit BGR image view.
     *
     * Args:
     *     image: Non-owning BGR image view.
     *
     * Returns:
     *     Detection result for the image.
     */
    DetectionResult predict(const ImageView& image);

    /**
     * Detects text boxes in a batch of 8-bit BGR image views.
     *
     * Args:
     *     images: Non-owning BGR image views.
     *
     * Returns:
     *     One DetectionResult per image view, in input order.
     */
    vector<DetectionResult> predict(
        const vector<ImageView>& images
    );

    /**
     * Detects text boxes in a batch of images loaded from disk.
     *
     * Args:
     *     image_paths: Paths to readable image files.
     *
     * Returns:
     *     One DetectionResult per path, in input order.
     *
     * Throws:
     *     std::invalid_argument: If an image cannot be read.
     */
    virtual vector<DetectionResult> predict(
        const vector<string>& image_paths
    ) = 0;

    /**
     * Detects text boxes in an image loaded from disk.
     *
     * Args:
     *     image_path: Path to a readable image file.
     *
     * Returns:
     *     Detection result for the image.
     *
     * Throws:
     *     std::invalid_argument: If the image cannot be read.
     */
    virtual DetectionResult predict(
        const string& image_path
    ) = 0;
};

} // namespace ppcpp
