#pragma once

#include <vector>
#include <string>
#include <opencv2/core.hpp>
#include <ppcpp/image/image_view.hpp>

namespace ppcpp {

using std::vector;
using std::string;
using cv::Mat;

/** A single decoded character token with its confidence. */
struct RecognizedToken {
    string token;     // Decoded character text.
    int token_id;     // Charset index of the token.
    float confidence; // Model probability for the token.
};

/** Recognition output for one image. */
struct RecognitionResult {
    string text;                    // Concatenated decoded text.
    vector<RecognizedToken> tokens; // Per-token decoding details.
    float average_confidence;       // Mean confidence over kept tokens.
};

/** Abstract interface for text-line recognition models. */
class TextRecognition {
public:
    virtual ~TextRecognition() = default;

    /**
     * Recognizes a batch of cropped text-line images.
     *
     * Args:
     *     images: Input BGR images; must not be empty.
     *
     * Returns:
     *     One RecognitionResult per input image, in input order.
     */
    virtual vector<RecognitionResult> predict(
        const vector<Mat>& images
    ) = 0;

    /**
     * Recognizes a single cropped text-line image.
     *
     * Args:
     *     image: Input BGR image.
     *
     * Returns:
     *     Recognition result for the image.
     */
    virtual RecognitionResult predict(
        const Mat& image
    ) = 0;

    /**
     * Recognizes a single 8-bit BGR image view.
     *
     * Args:
     *     image: Non-owning BGR image view.
     *
     * Returns:
     *     Recognition result for the image.
     */
    RecognitionResult predict(const ImageView& image);

    /**
     * Recognizes a batch of 8-bit BGR image views.
     *
     * Args:
     *     images: Non-owning BGR image views.
     *
     * Returns:
     *     One RecognitionResult per image view, in input order.
     */
    vector<RecognitionResult> predict(
        const vector<ImageView>& images
    );

    /**
     * Recognizes a batch of images loaded from disk.
     *
     * Args:
     *     image_paths: Paths to readable image files.
     *
     * Returns:
     *     One RecognitionResult per path, in input order.
     *
     * Throws:
     *     std::invalid_argument: If an image cannot be read.
     */
    virtual vector<RecognitionResult> predict(
        const vector<string>& image_paths
    ) = 0;

    /**
     * Recognizes an image loaded from disk.
     *
     * Args:
     *     image_path: Path to a readable image file.
     *
     * Returns:
     *     Recognition result for the image.
     *
     * Throws:
     *     std::invalid_argument: If the image cannot be read.
     */
    virtual RecognitionResult predict(
        const string& image_path
    ) = 0;
};

} // namespace ppcpp
