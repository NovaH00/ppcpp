#pragma once

#include <vector>
#include <string>
#include <unordered_map>
#include <opencv2/core.hpp>
#include <onnx_session/onnx_session.hpp>
#include "text_recognition.hpp"
#include <config/model_config.hpp>

namespace ppcpp {

using std::vector;
using std::string;
using std::unordered_map;

/** Model size variants for PP-OCRv6 text recognition. */
enum class PPOCRv6TRVariant {
    MEDIUM, // Medium model.
    SMALL,  // Small model.
    TINY    // Tiny model.
};

/**
 * Preprocessor for PP-OCRv6 text recognition inputs.
 *
 * Resizes each image to height 48, normalizes to [-1, 1] in BGR order,
 * converts HWC to CHW and right-pads a batch to a common width.
 */
class PPOCRv6Preprocessor {
public:
    PPOCRv6Preprocessor() = default;
    ~PPOCRv6Preprocessor() = default;

    /**
     * Preprocesses a batch of BGR text-line images.
     *
     * Args:
     *     images: Input images; must be non-empty 3-channel BGR images.
     *
     * Returns:
     *     CV_32F blob of shape (N, 3, 48, max_imgW), right-padded with 0.
     *
     * Throws:
     *     std::invalid_argument: If the batch or an image is invalid.
     */
    cv::Mat preprocess(const std::vector<cv::Mat>& images) const;

    /**
     * Preprocesses a single BGR text-line image.
     *
     * Args:
     *     image: Input 3-channel BGR image.
     *
     * Returns:
     *     CV_32F blob of shape (1, 3, 48, imgW).
     *
     * Throws:
     *     std::invalid_argument: If the image is invalid.
     */
    cv::Mat preprocess(const cv::Mat& image) const;

private:
    cv::Mat resize_norm_img(const cv::Mat& image) const;
    cv::Mat to_batch(const std::vector<cv::Mat>& imgs) const;

    static constexpr int imgH = 48;
    static constexpr int max_imgW = 3200;
};

/**
 * PP-OCRv6 text recognition model using ONNX Runtime.
 *
 * Loads the selected PP-OCRv6 recognition ONNX model and its charset from
 * `data/models/PP-OCRv6_<size>_rec_onnx/`, runs inference through ONNXSession
 * and performs CTC greedy decoding.
 */
class PPOCRv6TextRecognition: public TextRecognition {
public:
    /**
     * Constructs a PP-OCRv6 text recognition model.
     *
     * Args:
     *     variant: Model size variant.
     *     config: ONNX session configuration.
     *
     * Throws:
     *     std::invalid_argument: If model config values are invalid.
     *     std::runtime_error: If the model or metadata cannot be loaded.
     */
    PPOCRv6TextRecognition(
        PPOCRv6TRVariant variant = PPOCRv6TRVariant::MEDIUM,
        ModelConfig config = {}
    );
    ~PPOCRv6TextRecognition() override = default;

    PPOCRv6TextRecognition(PPOCRv6TextRecognition&&) noexcept = default;
    PPOCRv6TextRecognition& operator=(PPOCRv6TextRecognition&&) noexcept = default;
    PPOCRv6TextRecognition(const PPOCRv6TextRecognition&) = delete;
    PPOCRv6TextRecognition& operator=(const PPOCRv6TextRecognition&) = delete;

    using TextRecognition::predict;

    RecognitionResult predict(const Mat& image) override;

    vector<RecognitionResult> predict(
        const vector<Mat>& images
    ) override;

    RecognitionResult predict(const string& image_path) override;

    vector<RecognitionResult> predict(
        const vector<string>& image_paths
    ) override;

    /**
     * Maps a charset id to its label string.
     *
     * Args:
     *     id: Charset index.
     *
     * Returns:
     *     Label string for `id`.
     *
     * Throws:
     *     std::out_of_range: If `id` is outside the charset.
     */
    const std::string& id_to_label(int id) const;

    /**
     * Maps a label string to its charset id.
     *
     * Args:
     *     label: Label string.
     *
     * Returns:
     *     Charset index for `label`.
     *
     * Throws:
     *     std::invalid_argument: If `label` is unknown.
     */
    int label_to_id(const std::string& label) const;

private:
    PPOCRv6Preprocessor m_preprocessor{};
    ONNXSession m_onnx_session;

    vector<string> m_charset;
    unordered_map<string, int> m_label_to_id;
};

} // namespace ppcpp
