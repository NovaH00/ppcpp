# Third-Party Notices

`ppcpp` is distributed under the Apache License 2.0 (see `LICENSE`). This
distribution also bundles or depends on the following third-party components.
Each component remains under its own license; the full license texts are
included in the `licenses/` directory of the distribution (`dist/licenses/`).

## Bundled components

| Component | Version | License | Bundled files | License text |
|---|---|---|---|---|
| OpenCV | 5.x (`core`, `imgproc`, `imgcodecs`, `geometry`, `flann`) | Apache License 2.0 | `lib/libopencv_*.a`, `lib/liblibharfbuzz.a`, headers under `include/opencv5/` | `licenses/OpenCV-LICENSE.txt` and `licenses/opencv5/*` |
| ONNX Runtime | 1.32.0 | MIT | `lib/libonnxruntime.so*`, `lib/libonnxruntime_providers_shared.so`, headers under `include/` | `licenses/onnxruntime-LICENSE` and `licenses/onnxruntime-ThirdPartyNotices.txt` |
| yaml-cpp | bundled source tree | MIT | `lib/libyaml-cpp.a`, headers under `include/yaml-cpp/` | `licenses/yaml-cpp-LICENSE` |
| PP-OCRv6 ONNX models | PaddleOCR / PaddleX official ONNX models | Apache License 2.0 (see upstream model package) | `data/models/PP-OCRv6_*_onnx/` | See upstream PaddleOCR/PaddleX model repository |

## OpenCV

OpenCV is Copyright (C) 2000-2025, Intel Corporation, all rights reserved, and
is licensed under the Apache License 2.0. The OpenCV static libraries bundled in
`dist/lib/` were built with only the `core`, `imgproc`, `imgcodecs`, `geometry`,
and `flann` modules (plus their internal third-party dependencies).

Additional licenses for third-party code included in OpenCV (including
HarfBuzz, flatbuffers, dlpack, and SoftFloat) are reproduced under
`licenses/opencv5/`.

## ONNX Runtime

ONNX Runtime is licensed under the MIT License. The prebuilt package also
contains third-party components whose notices are provided in
`licenses/onnxruntime-ThirdPartyNotices.txt`.

## yaml-cpp

yaml-cpp is licensed under the MIT License. See `licenses/yaml-cpp-LICENSE`.

## PP-OCRv6 models

The ONNX model packages under `data/models/` originate from the PaddleOCR /
PaddleX official PP-OCRv6 ONNX model releases (`PP-OCRv6_{medium,small,tiny}_{rec,det}_onnx`).
PaddleOCR and PaddleX are Apache-2.0 licensed projects. Before redistributing
the model files, verify the license and attribution requirements of the
specific model packages you obtained.

## System dependencies

The bundled OpenCV static libraries and ONNX Runtime libraries link against
standard system libraries (for example `libjpeg`, `libpng`, `libwebp`,
`libtiff`, `zlib`, and the C/C++ runtime). These system libraries are not
redistributed in `dist/`; consumers are responsible for their own installation
and license compliance for those libraries.
