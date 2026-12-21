# ppcpp

C++17 ONNX Runtime implementation of PaddleOCR PP-OCRv6 text detection and text
recognition, with OpenCV image I/O.

All public headers live under the `ppcpp/` include prefix:

```cpp
#include <ppcpp/ppcpp.hpp> // umbrella: all public API

// or selective:
#include <ppcpp/text_detection/pp_ocrv6.hpp>
#include <ppcpp/text_recognition/pp_ocrv6.hpp>
#include <ppcpp/ocr_pipeline/ocr_pipeline.hpp>
#include <ppcpp/image/image_view.hpp>
```

## Usage

```cpp
#include <iostream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <ppcpp/text_detection/pp_ocrv6.hpp>
#include <ppcpp/text_recognition/pp_ocrv6.hpp>

int main() {
    cv::Mat image = cv::imread("page.png");

    // Text detection: returns quads in original image coordinates.
    ppcpp::PPOCRv6TextDetection detector(ppcpp::PPOCRv6TDVariant::MEDIUM);
    const ppcpp::DetectionResult detection = detector.predict(image);

    for (const auto& box : detection.text_boxes) {
        std::cout
            << "box: (" << box.top_left.x << ", " << box.top_left.y << ") ("
            << box.top_right.x << ", " << box.top_right.y << ") ("
            << box.bottom_right.x << ", " << box.bottom_right.y << ") ("
            << box.bottom_left.x << ", " << box.bottom_left.y << ")"
            << " score=" << box.confidence << '\n';
    }

    // Text recognition: input is a cropped text-line image (BGR).
    ppcpp::PPOCRv6TextRecognition recognizer(ppcpp::PPOCRv6TRVariant::MEDIUM);
    cv::Mat line = cv::imread("line.png");
    const ppcpp::RecognitionResult result = recognizer.predict(line);
    std::cout << "text: '" << result.text << "' (confidence="
              << result.average_confidence << ")\n";

    return 0;
}
```

All public API types live in `namespace ppcpp`. Model size variants are
`PPOCRv6TDVariant` / `PPOCRv6TRVariant` (`MEDIUM`, `SMALL`, `TINY`). Both
constructors accept an optional `ppcpp::ModelConfig` for ONNX Runtime session
settings (threads, graph optimization, memory arena, etc.).

At runtime the library locates `data/models/` in this order:

1. `PPCPP_DATA_DIR` environment variable, if set.
2. `<parent of the shared library/executable directory>/data` (works with the
   distributed layout: `dist/lib/libppcpp.so` + `dist/data/`).
3. The compile-time data path from the build.

## Full OCR Pipeline

`ppcpp::OCRPipeline` composes a text detector and a text recognizer into a
single detection -> perspective crop -> recognition flow. It owns the models,
returns extracted text together with the original-image box coordinates, and
orders lines in reading order (top-to-bottom, then left-to-right).

```cpp
#include <iostream>
#include <memory>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <ppcpp/ocr_pipeline/ocr_pipeline.hpp>
#include <ppcpp/text_detection/pp_ocrv6.hpp>
#include <ppcpp/text_recognition/pp_ocrv6.hpp>

int main() {
    cv::Mat image = cv::imread("page.png");

    ppcpp::OCRPipeline pipeline(
        std::make_unique<ppcpp::PPOCRv6TextDetection>(
            ppcpp::PPOCRv6TDVariant::MEDIUM
        ),
        std::make_unique<ppcpp::PPOCRv6TextRecognition>(
            ppcpp::PPOCRv6TRVariant::MEDIUM
        )
    );

    const ppcpp::OCRResult result = pipeline.predict(image);

    for (const ppcpp::OCRLine& line : result.lines) {
        std::cout << "'" << line.text << "'"
                  << " det=" << line.detection_confidence
                  << " rec=" << line.recognition_confidence
                  << " TL(" << line.box.top_left.x << ", " << line.box.top_left.y << ")"
                  << " BR(" << line.box.bottom_right.x << ", " << line.box.bottom_right.y << ")"
                  << '\n';

        const std::vector<cv::Point> quad = {
            {static_cast<int>(line.box.top_left.x), static_cast<int>(line.box.top_left.y)},
            {static_cast<int>(line.box.top_right.x), static_cast<int>(line.box.top_right.y)},
            {static_cast<int>(line.box.bottom_right.x), static_cast<int>(line.box.bottom_right.y)},
            {static_cast<int>(line.box.bottom_left.x), static_cast<int>(line.box.bottom_left.y)},
        };
        cv::polylines(image, quad, true, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
    }

    cv::imwrite("page_ocr.png", image);
    return 0;
}
```

Each `ppcpp::OCRLine` exposes:

- `box`: `DetectedTextBox` with `top_left`, `top_right`, `bottom_right`,
  `bottom_left` and `confidence` in original image coordinates.
- `text`: concatenated recognized text.
- `tokens`: `vector<RecognizedToken>` with per-character id, text and confidence.
- `detection_confidence` and `recognition_confidence`: scores from both stages.

Optional filtering/ordering is controlled by `ppcpp::OCRPipelineConfig`
(`sort_y_tolerance`, `keep_empty_text`, `min_detection_confidence`,
`min_recognition_confidence`):

```cpp
ppcpp::OCRPipelineConfig config;
config.sort_y_tolerance = 4.0f;
config.keep_empty_text = false;
config.min_detection_confidence = 0.3f;
config.min_recognition_confidence = 0.5f;

ppcpp::OCRPipeline pipeline(
    std::make_unique<ppcpp::PPOCRv6TextDetection>(),
    std::make_unique<ppcpp::PPOCRv6TextRecognition>(),
    config
);
```

The models are owned via `std::unique_ptr` and moved into the pipeline; both
`PPOCRv6TextDetection` and `PPOCRv6TextRecognition` are movable, so stack
instances can be moved in as
`std::make_unique<ppcpp::PPOCRv6TextDetection>(std::move(detector))`.

### Raw image buffers (`ImageView`)

For callers with raw 8-bit BGR buffers (camera frames, screenshots, other
vision libraries), pass a non-owning `ppcpp::ImageView` instead of a `cv::Mat`:

```cpp
#include <ppcpp/image/image_view.hpp>

// pixels: 8-bit BGR, tightly packed or row-strided
ppcpp::ImageView view(
    pixels.data(),
    width,
    height,
    stride_bytes // optional; defaults to width * 3
);

ppcpp::OCRResult result = pipeline.predict(view);

ppcpp::PPOCRv6TextDetection detector;
ppcpp::DetectionResult boxes = detector.predict(view);

ppcpp::PPOCRv6TextRecognition recognizer;
ppcpp::RecognitionResult text = recognizer.predict(view);
```

`ImageView` does not own memory; the buffer must remain valid for the duration
of the `predict()` call. The existing `cv::Mat` and file-path overloads remain
available and unchanged.

## Integrating with CMake

Requirements: CMake >= 3.20, a C++17 compiler (GCC 11+ recommended; tested
with GCC 13 and 14), and standard system libraries required by OpenCV
(`libjpeg`, `libpng`, `libwebp`, `libtiff`, `zlib`, `libdl`, `libpthread`).

### From a downloaded distribution (`dist/`)

The distribution contains `data/`, `include/`, `lib/`, `licenses/`
(`LICENSE`, `THIRD_PARTY_NOTICES.md`, and third-party license texts), and a
CMake package configuration (`lib/cmake/ppcpp/ppcppConfig.cmake`):

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_app LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Path to the unzipped/copied ppcpp distribution directory
set(PPCPP_DIST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/ppcpp")
list(PREPEND CMAKE_PREFIX_PATH "${PPCPP_DIST_DIR}")

find_package(ppcpp CONFIG REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE ppcpp::ppcpp)
# or link the static library:
# target_link_libraries(my_app PRIVATE ppcpp::ppcpp_static)
```

`ppcpp::ppcpp` carries the required include directories, bundled OpenCV
libraries, ONNX Runtime, and C++17 compile feature. `libppcpp.so` has
`RUNPATH = $ORIGIN`, so it finds `libonnxruntime.so` in `dist/lib/` and models
via `dist/data/` without extra setup.

### From the cloned library

Clone this repository and add it as a subdirectory (or place it next to your
project):

```cmake
cmake_minimum_required(VERSION 3.20)
project(my_app LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(third_party/ppcpp)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE ppcpp_shared)
# or link the static library:
# target_link_libraries(my_app PRIVATE ppcpp_static)
```

The `ppcpp_shared`/`ppcpp_static` targets propagate the required public include
directories (including `<ppcpp/onnx_session/...>` and `<ppcpp/config/...>`) and third-party
link dependencies (`opencv_deps`, `onnxruntime`, `config`).

Alternatively, build the cloned project first and use its `build/dist/`
directory with the distribution instructions above.

## Building the project

Requirements: CMake >= 3.20 and a C++17 compiler (GCC 11+ recommended; tested
with GCC 13 and 14). Third-party dependencies are bundled in `thirdparty/`
(OpenCV built with `core,imgproc,imgcodecs,geometry`, ONNX Runtime 1.32.0,
yaml-cpp).

```shell
cmake -S . -B build
cmake --build build -j$(nproc)
```

This produces:

- `build/libppcpp.a` and `build/libppcpp.so`
- `build/dist/` — self-contained distribution with `data/`, `include/`, and
  `lib/` (current library plus bundled OpenCV, ONNX Runtime, and yaml-cpp)

The demo lives in `demo/` and builds separately against `build/dist/`:

```shell
cmake -S demo -B demo/build
cmake --build demo/build -j$(nproc)
```

Run `./demo/build/ppcpp_demo` from a directory containing `many_words.png` to
produce `many_words_comparison.png` (original image with detection boxes on the
left, extracted text lines on the right).

See `docs/build_and_distribution.md` for architecture, distribution contents,
and runtime data resolution details.
