#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include <ppcpp/ocr_pipeline/ocr_pipeline.hpp>
#include <ppcpp/text_detection/pp_ocrv6.hpp>
#include <ppcpp/text_recognition/pp_ocrv6.hpp>

// Number of images to process per benchmark case:
//   - sequential mode calls predict(single image) N times
//   - batch mode calls predict(vector of N images) once
constexpr int N = 10;

namespace {

using Clock = std::chrono::steady_clock;

template <typename Fn>
double measure_ms(Fn&& fn) {
    const auto start = Clock::now();
    fn();
    const auto end = Clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void print_result(
    const std::string& stage,
    const std::string& mode,
    int image_count,
    double total_ms,
    double sequential_per_image_ms
) {
    const double per_image_ms = total_ms / static_cast<double>(image_count);
    double speedup = 0.0;
    if (sequential_per_image_ms > 0.0) {
        speedup = sequential_per_image_ms / per_image_ms;
    }

    std::cout << std::left << std::setw(10) << stage
              << std::setw(24) << mode
              << std::right << std::setw(5) << image_count
              << "  total=" << std::setw(9) << std::fixed << std::setprecision(2)
              << total_ms << " ms"
              << "  per_image=" << std::setw(8) << per_image_ms << " ms"
              << "  speedup=" << std::setw(6) << std::setprecision(2)
              << speedup << "x\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string input_path = argc > 1 ? argv[1] : "words.png";

    cv::Mat image = cv::imread(input_path, cv::IMREAD_COLOR);
    if (image.empty() && argc <= 1) {
        input_path = "demo/words.png";
        image = cv::imread(input_path, cv::IMREAD_COLOR);
    }
    if (image.empty()) {
        std::cout << "Failed to read image: " << input_path << '\n';
        return 1;
    }

    std::cout << "Benchmark input: " << input_path
              << " (" << image.cols << "x" << image.rows << ")\n\n";

    std::vector<cv::Mat> batch(static_cast<std::size_t>(N), image);

    auto detector = std::make_unique<ppcpp::PPOCRv6TextDetection>(
        ppcpp::PPOCRv6TDVariant::SMALL
    );
    auto recognizer = std::make_unique<ppcpp::PPOCRv6TextRecognition>(
        ppcpp::PPOCRv6TRVariant::SMALL
    );

    std::size_t sink = 0;

    // Warm-up so model/session initialization is not measured.
    sink += detector->predict(image).text_boxes.size();
    sink += recognizer->predict(image).tokens.size();

    std::cout << std::left << std::setw(10) << "stage"
              << std::setw(24) << "mode" << "count" << '\n';
    std::cout << std::string(72, '-') << '\n';

    // Detection
    const double det_seq_ms = measure_ms([&] {
        for (int i = 0; i < N; ++i) {
            sink += detector->predict(image).text_boxes.size();
        }
    });
    const double det_seq_per_image = det_seq_ms / N;
    print_result("detection", "Nx single predict", N, det_seq_ms, det_seq_per_image);

    const double det_batch_ms = measure_ms([&] {
        const auto result = detector->predict(batch);
        for (const auto& r : result) sink += r.text_boxes.size();
    });
    print_result("detection", "1x batch predict", N, det_batch_ms, det_seq_per_image);

    // Recognition
    const double rec_seq_ms = measure_ms([&] {
        for (int i = 0; i < N; ++i) {
            sink += recognizer->predict(image).tokens.size();
        }
    });
    const double rec_seq_per_image = rec_seq_ms / N;
    print_result("recognition", "Nx single predict", N, rec_seq_ms, rec_seq_per_image);

    const double rec_batch_ms = measure_ms([&] {
        const auto result = recognizer->predict(batch);
        for (const auto& r : result) sink += r.tokens.size();
    });
    print_result("recognition", "1x batch predict", N, rec_batch_ms, rec_seq_per_image);

    // Pipeline (reuse the same models by moving them into the pipeline)
    ppcpp::OCRPipeline pipeline(
        std::move(detector),
        std::move(recognizer)
    );

    sink += pipeline.predict(image).lines.size(); // warm-up

    const double pipe_seq_ms = measure_ms([&] {
        for (int i = 0; i < N; ++i) {
            sink += pipeline.predict(image).lines.size();
        }
    });
    const double pipe_seq_per_image = pipe_seq_ms / N;
    print_result("pipeline", "Nx single predict", N, pipe_seq_ms, pipe_seq_per_image);

    const double pipe_batch_ms = measure_ms([&] {
        const auto result = pipeline.predict(batch);
        for (const auto& r : result) sink += r.lines.size();
    });
    print_result("pipeline", "1x batch predict", N, pipe_batch_ms, pipe_seq_per_image);

    std::cout << "\n(sink=" << sink << ")\n";
    return 0;
}
