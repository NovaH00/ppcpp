# Build, Architecture, and Distribution

This document describes the C++ PP-OCRv6 text recognition/detection project:
module layout, build commands, the `build/dist/` distribution folder, and how
the demo is built separately.

## Architecture

```text
include/                        # Top-level public umbrella headers
  ppcpp/ppcpp.hpp               # Includes all public ppcpp headers
src/
  config/
    include/ppcpp/config/
      model_config.hpp          # ModelConfig: ONNX Runtime session options
      data_path.hpp             # Relocatable data/ directory resolution
  onnx_session/                 # Internal inference wrapper (ONNX Runtime)
    include/ppcpp/onnx_session/
      onnx_session.hpp          # ONNXSession, TensorInput, make_tensor_input
    onnx_session.cpp
  text_recognition/             # PP-OCRv6 text recognition module
    include/ppcpp/text_recognition/
      text_recognition.hpp      # TextRecognition interface, result structs
      pp_ocrv6.hpp              # PPOCRv6Preprocessor + PPOCRv6TextRecognition
    src/
      pp_ocrv6.cpp              # Model paths, charset loading, CTC decoding
      pp_ocrv6_preprocessor.cpp # Resize/normalize preprocessing
  image/                        # ImageView (non-owning raw BGR image view)
    include/ppcpp/image/image_view.hpp
  ocr_pipeline/                 # Detection -> crop -> recognition orchestration
    include/ppcpp/ocr_pipeline/
      ocr_pipeline.hpp          # OCRPipeline, OCRResult, OCRLine, OCRPipelineConfig
    src/ocr_pipeline.cpp
  text_detection/               # PP-OCRv6 text detection module
    include/ppcpp/text_detection/
      text_detection.hpp        # TextDetection interface, box/result structs
      pp_ocrv6.hpp              # DetectionConfig, preprocessor, PPOCRv6TextDetection
    src/
      pp_ocrv6.cpp              # Model paths, YAML config, preprocessing, inference
      db_postprocess.hpp/.cpp   # DB postprocessing (internal)
demo/                           # Standalone comparison demo (separate CMake)
```

All public API types and functions live in `namespace ppcpp`. Each model
module owns its preprocessing; `onnx_session` is an internal shared wrapper
and `config` holds headers shared between modules.

### Model data

Models live under `data/models/`:

```text
data/models/
  PP-OCRv6_medium_rec_onnx/inference.onnx, inference.yml
  PP-OCRv6_small_rec_onnx/inference.onnx, inference.yml
  PP-OCRv6_tiny_rec_onnx/inference.onnx, inference.yml
  PP-OCRv6_medium_det_onnx/inference.onnx, inference.yml
  PP-OCRv6_small_det_onnx/inference.onnx, inference.yml
  PP-OCRv6_tiny_det_onnx/inference.onnx, inference.yml
```

At runtime `ppcpp::data_dir()` resolves the `data/` directory in this order:

1. `PPCPP_DATA_DIR` environment variable, if set.
2. `<parent of the shared library/executable directory>/data` (matches the
   distributed layout `dist/lib/libppcpp.so` + `dist/data/`).
3. The compile-time `PPCPP_DATA_DIR` path (`<build>/data`).

The recognition charset is read from the recognition model's `inference.yml`
(`PostProcess.character_dict`). Detection postprocessing parameters
(`thresh`, `box_thresh`, `unclip_ratio`, `max_candidates`) and normalization
values are read from the detection model's `inference.yml`.

## Building the library

Requirements: CMake >= 3.20 and a C++17 compiler (GCC 11+ recommended, tested
with GCC 13 and 14; the compiler is not hardcoded in the CMake files). Third-party
dependencies are bundled under `thirdparty/` (OpenCV built with
`core,imgproc,imgcodecs,geometry` — see
[opencv_cmake_command.md](opencv_cmake_command.md), ONNX Runtime 1.32.0, and
yaml-cpp).

```shell
cmake -S . -B build
cmake --build build -j$(nproc)
```

This produces:

- `build/libppcpp.a` and `build/libppcpp.so`
- `build/data/` (copy of `data/`)
- `build/dist/` — self-contained distribution directory, including
  `THIRD_PARTY_NOTICES.md` and bundled license texts under `licenses/`

## Distribution layout (`build/dist/`)

```text
build/dist/
  LICENSE                       # Project license
  THIRD_PARTY_NOTICES.md        # Third-party component notices
  licenses/                     # Full third-party license texts
  data/                         # Model files and inference.yml metadata
  include/
    ppcpp/                      # All ppcpp public headers
      ppcpp.hpp                 # Umbrella header including the full public API
      image/                    # image_view.hpp
      config/                   # model_config.hpp, data_path.hpp
      onnx_session/             # onnx_session.hpp
      text_recognition/         # public recognition headers
      text_detection/           # public detection headers
      ocr_pipeline/             # public pipeline headers
    opencv5/                    # OpenCV headers (include path: include/opencv5)
    yaml-cpp/                   # yaml-cpp headers
    *.h, core/                  # ONNX Runtime headers
  lib/
    cmake/ppcpp/                # ppcppConfig.cmake + version file
    libppcpp.so, libppcpp.a     # Current library (shared and static)
    libonnxruntime.so*          # ONNX Runtime shared libraries
    libonnxruntime_providers_shared.so
    libopencv_*.a               # OpenCV static libraries
    liblibharfbuzz.a            # OpenCV dependency
    libyaml-cpp.a               # yaml-cpp static library
```

`libppcpp.so` is linked with `RUNPATH = $ORIGIN`, so copying `dist/` anywhere
keeps working as long as the `data/`, `include/`, and `lib/` layout is
preserved. Consumers still need standard system libraries required by OpenCV
(`libjpeg`, `libpng`, `libwebp`, `libtiff`, `zlib`, `libdl`, `libpthread`).

The distribution includes a CMake package config
(`lib/cmake/ppcpp/ppcppConfig.cmake`) exposing `ppcpp::ppcpp` and
`ppcpp::ppcpp_static`:

```cmake
list(PREPEND CMAKE_PREFIX_PATH "/path/to/ppcpp/dist")
find_package(ppcpp CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE ppcpp::ppcpp)
```

The imported targets carry include directories (`include` and
`include/opencv5`), the bundled OpenCV static libraries, ONNX Runtime, system
link dependencies, and the `cxx_std_17` compile feature. No manual library
paths or link order are required. See `demo/CMakeLists.txt`.

## Building and running the demo

The demo is intentionally kept outside the root CMake project and builds
against the distribution:

```shell
cmake -S demo -B demo/build
cmake --build demo/build -j$(nproc)
```

By default `demo/CMakeLists.txt` looks for `../build/dist`; override with:

```shell
cmake -S demo -B demo/build -DPPCPP_DIST_DIR=/path/to/dist
```

Run from a directory containing `many_words.png`:

```shell
./demo/build/ppcpp_demo
```

The demo detects text boxes, perspective-crops each box, recognizes the text
line, and writes `many_words_comparison.png`: the original image with green
detection quads on the left and a same-sized canvas with the extracted text
lines on the right.

## Public API summary

Recognition:

```cpp
#include <ppcpp/text_recognition/pp_ocrv6.hpp>

ppcpp::PPOCRv6TextRecognition recognizer(ppcpp::PPOCRv6TRVariant::MEDIUM);
ppcpp::RecognitionResult result = recognizer.predict(cv::imread("line.png"));
```

Detection:

```cpp
#include <ppcpp/text_detection/pp_ocrv6.hpp>

ppcpp::PPOCRv6TextDetection detector(ppcpp::PPOCRv6TDVariant::MEDIUM);
ppcpp::DetectionResult result = detector.predict(cv::imread("page.png"));
for (const auto& box : result.text_boxes) {
    // box.top_left, box.top_right, box.bottom_right, box.bottom_left
    // box.confidence
}
```

Both constructors accept an optional `ppcpp::ModelConfig` for ONNX Runtime
session settings. Validation failures throw `std::invalid_argument` (or
`std::out_of_range`/`std::invalid_argument` for charset lookups). Vector
overloads process each image independently (`predict(vector)` loops over
single-image `predict` calls).

## Further reading

- [detection.md](detection.md) — PP-OCRv6 detection preprocessing, ONNX I/O,
  and DB postprocessing details.
- [preprocess_text_recognition.md](preprocess_text_recognition.md) — recognition
  preprocessing steps.
- [tokenize_text_recognition.md](tokenize_text_recognition.md) — recognition
  charset/ID mapping and CTC decoding.
- [opencv_cmake_command.md](opencv_cmake_command.md) — recommended OpenCV build
  configuration.

## OCR pipeline

`ppcpp::OCRPipeline` composes a `TextDetection` and a `TextRecognition` model
(owned via `std::unique_ptr` and passed with `std::move`), perspective-crops each
detected quad, runs recognition, filters by confidence if configured, and returns
`OCRResult` lines sorted in reading order. Each `OCRLine` contains the original
`DetectedTextBox` coordinates, recognized text, token details, and both
detection and recognition confidences.

### Raw image views (`ImageView`)

`ppcpp::ImageView` (header `<ppcpp/image/image_view.hpp>`) is a non-owning 8-bit BGR
image view. It wraps raw buffers such as camera frames, screenshots or buffers
from other vision libraries without exposing OpenCV types in the call:

```cpp
#include <ppcpp/image/image_view.hpp>

// pixels: 8-bit BGR buffer, tightly packed or row-strided
ppcpp::ImageView view(
    pixels.data(), // const std::uint8_t*
    width,
    height,
    stride_bytes   // optional, defaults to width * 3
);

ppcpp::OCRPipeline pipeline(
    std::make_unique<ppcpp::PPOCRv6TextDetection>(),
    std::make_unique<ppcpp::PPOCRv6TextRecognition>()
);

ppcpp::OCRResult result = pipeline.predict(view);
```

- Constructor validation (throws `std::invalid_argument`): non-null data,
  positive width/height, and stride at least `width * 3`.
- Accessors: `data()`, `width()`, `height()`, `stride_bytes()`.
- The view does not own memory; the underlying buffer must stay valid until
  `predict()` returns.
- Overloads are available on `TextDetection`, `TextRecognition`,
  `PPOCRv6TextDetection`, `PPOCRv6TextRecognition`, and `OCRPipeline` for both
  single `ImageView` and `vector<ImageView>` inputs. They are additive: the
  existing `cv::Mat` and file-path overloads remain unchanged and source/ABI
  compatible.
