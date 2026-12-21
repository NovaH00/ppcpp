#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>

#include <ppcpp/ocr_pipeline/ocr_pipeline.hpp>
#include <ppcpp/text_detection/pp_ocrv6.hpp>
#include <ppcpp/text_recognition/pp_ocrv6.hpp>

int main() {
    const std::string input_path = "many_words.png";
    const std::string output_path = "many_words_comparison.png";

    cv::Mat img = cv::imread(input_path);
    if (img.empty()) {
        std::cout << "Failed to read image: " << input_path << '\n';
        return 1;
    }

    ppcpp::OCRPipeline pipeline(
        std::make_unique<ppcpp::PPOCRv6TextDetection>(
            ppcpp::PPOCRv6TDVariant::MEDIUM
        ),
        std::make_unique<ppcpp::PPOCRv6TextRecognition>(
            ppcpp::PPOCRv6TRVariant::MEDIUM
        )
    );

    const ppcpp::OCRResult result = pipeline.predict(img);

    // Left panel: original image with detection boxes.
    cv::Mat left_panel = img.clone();

    for (const auto& line : result.lines) {
        const auto& box = line.box;
        const std::vector<cv::Point> quad = {
            cv::Point(static_cast<int>(box.top_left.x), static_cast<int>(box.top_left.y)),
            cv::Point(static_cast<int>(box.top_right.x), static_cast<int>(box.top_right.y)),
            cv::Point(static_cast<int>(box.bottom_right.x), static_cast<int>(box.bottom_right.y)),
            cv::Point(static_cast<int>(box.bottom_left.x), static_cast<int>(box.bottom_left.y)),
        };

        cv::polylines(
            left_panel,
            quad,
            true,
            cv::Scalar(0, 255, 0),
            2,
            cv::LINE_AA
        );
    }

    // Right panel: same-size canvas showing the extracted text lines.
    cv::Mat right_panel(img.rows, img.cols, img.type(), cv::Scalar(24, 24, 24));

    constexpr int margin = 12;
    constexpr int line_spacing = 4;
    constexpr double font_scale = 0.6;
    constexpr int thickness = 1;

    int baseline = 0;
    const cv::Size sample_size = cv::getTextSize(
        "Ag",
        cv::FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness,
        &baseline
    );
    const int row_height = sample_size.height + baseline + line_spacing;

    int y = margin + sample_size.height;
    std::size_t index = 1;

    for (const auto& line : result.lines) {
        const std::string label = std::to_string(index) + ". " + line.text;

        if (y + baseline + margin > right_panel.rows) {
            break;
        }

        cv::putText(
            right_panel,
            label,
            cv::Point(margin, y),
            cv::FONT_HERSHEY_SIMPLEX,
            font_scale,
            cv::Scalar(235, 235, 235),
            thickness,
            cv::LINE_AA
        );

        std::cout << label << '\n';
        y += row_height;
        ++index;
    }

    // Side-by-side composition: original (with boxes) | extracted text canvas.
    cv::Mat comparison;
    cv::hconcat(left_panel, right_panel, comparison);

    std::cout << "Detected and recognized " << result.lines.size()
              << " boxes (" << (index - 1) << " shown)\n";

    if (!cv::imwrite(output_path, comparison)) {
        std::cout << "Failed to write image: " << output_path << '\n';
        return 1;
    }

    std::cout << "Saved comparison to " << output_path << '\n';
    return 0;
}
