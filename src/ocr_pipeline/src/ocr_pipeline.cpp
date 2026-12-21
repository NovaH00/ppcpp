#include <ppcpp/ocr_pipeline/ocr_pipeline.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/geometry.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace ppcpp {

namespace {

cv::Mat image_view_to_mat(const ImageView& image) {
    return cv::Mat(
        image.height(),
        image.width(),
        CV_8UC3,
        const_cast<std::uint8_t*>(image.data()),
        static_cast<std::size_t>(image.stride_bytes())
    );
}

float point_distance(
    const ImagePoint& a,
    const ImagePoint& b
) {
    return std::hypot(a.x - b.x, a.y - b.y);
}

// Crops a detected (possibly rotated) quad into an upright text-line image.
cv::Mat crop_text_box(
    const cv::Mat& image,
    const DetectedTextBox& box
) {
    const float width = std::max(
        point_distance(box.top_left, box.top_right),
        point_distance(box.bottom_left, box.bottom_right)
    );
    const float height = std::max(
        point_distance(box.top_left, box.bottom_left),
        point_distance(box.top_right, box.bottom_right)
    );

    const int crop_w = std::max(1, static_cast<int>(std::lround(width)));
    const int crop_h = std::max(1, static_cast<int>(std::lround(height)));

    const cv::Point2f src[4] = {
        {box.top_left.x, box.top_left.y},
        {box.top_right.x, box.top_right.y},
        {box.bottom_right.x, box.bottom_right.y},
        {box.bottom_left.x, box.bottom_left.y},
    };

    const cv::Point2f dst[4] = {
        {0.0f, 0.0f},
        {static_cast<float>(crop_w - 1), 0.0f},
        {static_cast<float>(crop_w - 1), static_cast<float>(crop_h - 1)},
        {0.0f, static_cast<float>(crop_h - 1)},
    };

    const cv::Mat transform = cv::getPerspectiveTransform(src, dst);

    cv::Mat crop;
    cv::warpPerspective(
        image,
        crop,
        transform,
        cv::Size(crop_w, crop_h),
        cv::INTER_CUBIC,
        cv::BORDER_REPLICATE
    );

    return crop;
}

void sort_reading_order(
    std::vector<OCRLine>& lines,
    float y_tolerance
) {
    if (lines.empty()) {
        return;
    }

    std::sort(
        lines.begin(),
        lines.end(),
        [](const OCRLine& a, const OCRLine& b) {
            return a.box.top_left.y < b.box.top_left.y;
        }
    );

    std::vector<OCRLine> ordered;
    ordered.reserve(lines.size());

    std::size_t row_begin = 0;
    while (row_begin < lines.size()) {
        const float row_y = lines[row_begin].box.top_left.y;
        std::size_t row_end = row_begin + 1;

        while (row_end < lines.size() &&
               std::abs(lines[row_end].box.top_left.y - row_y) <= y_tolerance) {
            ++row_end;
        }

        std::sort(
            lines.begin() + static_cast<std::ptrdiff_t>(row_begin),
            lines.begin() + static_cast<std::ptrdiff_t>(row_end),
            [](const OCRLine& a, const OCRLine& b) {
                return a.box.top_left.x < b.box.top_left.x;
            }
        );

        for (std::size_t i = row_begin; i < row_end; ++i) {
            ordered.push_back(std::move(lines[i]));
        }

        row_begin = row_end;
    }

    lines = std::move(ordered);
}

} // namespace

OCRPipeline::OCRPipeline(
    std::unique_ptr<TextDetection> detector,
    std::unique_ptr<TextRecognition> recognizer,
    OCRPipelineConfig config
)
    : m_detector(std::move(detector)),
      m_recognizer(std::move(recognizer)),
      m_config(config) {
    if (!m_detector) {
        throw std::invalid_argument("Detector must not be null");
    }

    if (!m_recognizer) {
        throw std::invalid_argument("Recognizer must not be null");
    }

    if (m_config.sort_y_tolerance < 0.0f) {
        throw std::invalid_argument("sort_y_tolerance must be non-negative");
    }
}

OCRResult OCRPipeline::predict(const cv::Mat& image) const {
    if (image.empty()) {
        throw std::invalid_argument("Input image is empty");
    }

    const DetectionResult detection = m_detector->predict(image);

    OCRResult result;
    result.lines.reserve(detection.text_boxes.size());

    for (const DetectedTextBox& box : detection.text_boxes) {
        if (box.confidence < m_config.min_detection_confidence) {
            continue;
        }

        const cv::Mat crop = crop_text_box(image, box);
        RecognitionResult recognition = m_recognizer->predict(crop);

        if (recognition.average_confidence <
            m_config.min_recognition_confidence) {
            continue;
        }

        if (!m_config.keep_empty_text && recognition.text.empty()) {
            continue;
        }

        result.lines.push_back(OCRLine{
            box,
            std::move(recognition.text),
            std::move(recognition.tokens),
            box.confidence,
            recognition.average_confidence
        });
    }

    sort_reading_order(result.lines, m_config.sort_y_tolerance);
    return result;
}

std::vector<OCRResult> OCRPipeline::predict(
    const std::vector<cv::Mat>& images
) const {
    std::vector<OCRResult> results;
    results.reserve(images.size());

    for (const cv::Mat& image : images) {
        results.push_back(predict(image));
    }

    return results;
}

OCRResult OCRPipeline::predict(const std::string& image_path) const {
    cv::Mat image = cv::imread(image_path);

    if (image.empty()) {
        throw std::invalid_argument("Failed to read image: " + image_path);
    }

    return predict(image);
}

std::vector<OCRResult> OCRPipeline::predict(
    const std::vector<std::string>& image_paths
) const {
    std::vector<OCRResult> results;
    results.reserve(image_paths.size());

    for (const std::string& image_path : image_paths) {
        results.push_back(predict(image_path));
    }

    return results;
}

OCRResult OCRPipeline::predict(const ImageView& image) const {
    return predict(image_view_to_mat(image));
}

std::vector<OCRResult> OCRPipeline::predict(
    const std::vector<ImageView>& images
) const {
    std::vector<OCRResult> results;
    results.reserve(images.size());

    for (const ImageView& image : images) {
        results.push_back(predict(image));
    }

    return results;
}

} // namespace ppcpp
