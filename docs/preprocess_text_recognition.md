# PP-OCRv6_medium_rec ONNX Preprocessing Steps

This document describes the image preprocessing pipeline for `TextRecognition(model_name="PP-OCRv6_medium_rec", engine="onnxruntime")` in [main.py](file:///home/nova/src/playground/python/main.py#L4-L5).

## TL;DR (Simplified Pipeline)

1. Read the image with OpenCV in **BGR** `HWC` `uint8` format.
2. Compute `imgW = min(3200, int(48 * max(320 / 48, w / h)))` and `resized_w = min(imgW, math.ceil(48 * (w / h)))`.
3. Resize the image to `(resized_w, 48)` with `cv2.resize` (bilinear).
4. Cast to `float32`, transpose `HWC -> CHW`, and normalize with `(x / 255.0 - 0.5) / 0.5` (range `[-1, 1]`).
5. Right-pad with `0.0` to width `imgW` (and to the max width in the batch), then stack to `(N, 3, 48, W)` and feed to ONNX Runtime.

## Predictor and Config

- `TextRecognition` ([text_recognition.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddleocr/_models/text_recognition.py#L23-L33)) sets `input_shape=None`.
- With `engine="onnxruntime"`, PaddleX selects `TextRecRunnerPredictor` ([__init__.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/inference/models/text_recognition/__init__.py#L49-L107)) and `ONNXRuntimeRunner` ([onnxruntime_runner.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/inference/models/runners/onnxruntime_runner.py#L72-L117)).
- The preprocessing config for `PP-OCRv6_medium_rec` ([inference_meta.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/modules/base/utils/pdparams2safetensors/inference_meta.py#L307-L331), [inference_meta.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/modules/base/utils/pdparams2safetensors/inference_meta.py#L575-L579)) defines four `transform_ops`:
  1. `DecodeImage`: `{"channel_first": False, "img_mode": "BGR"}`
  2. `MultiLabelEncode` (ignored during inference)
  3. `RecResizeImg`: `{"image_shape": [3, 48, 320]}`
  4. `KeepKeys` (ignored during inference)

## Step-by-Step Pipeline

`TextRecRunnerPredictor.process` ([predictor.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/inference/models/text_recognition/predictor.py#L156-L166)) runs the steps below before `ONNXRuntimeRunner` executes the ONNX graph.

### 1. Decode Image (`ReadImage`)

Source: [image_reader.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/inference/common/reader/image_reader.py#L27-L66)

1. Read the image file with OpenCV (`cv2.IMREAD_COLOR`).
2. Keep the image in `uint8` `HWC` layout with **BGR** channel order (`img_mode="BGR"`, `channel_first=False`).
3. Validate that the array has at least 2 dimensions and positive height and width (`validate_text_rec_image_array`).

### 2. Resize, Normalize, and Right-Pad (`OCRReisizeNormImg`)

Source: [processors.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/inference/models/text_recognition/processors.py#L47-L97)

Parameters: `rec_image_shape = [3, 48, 320]` (`imgC=3`, `imgH=48`, `imgW=320`), `max_imgW = 3200`, `input_shape = None`.

1. Compute the target width from the input image dimensions `(h, w)`:
   ```python
   max_wh_ratio = max(320 / 48, w / h)
   imgW = int(48 * max_wh_ratio)
   ```
2. Resize the image with `cv2.resize` (default bilinear interpolation):
   - If `imgW > 3200`: resize directly to `(3200, 48)` and set `resized_w = 3200`, `imgW = 3200`.
   - Otherwise: set `resized_w = min(imgW, math.ceil(48 * (w / h)))` and resize to `(resized_w, 48)`.
3. Cast the resized image to `float32`.
4. Transpose from `HWC` `(48, resized_w, 3)` to `CHW` `(3, 48, resized_w)`.
5. Scale and normalize pixel values to `[-1, 1]`:
   ```python
   resized_image = (resized_image / 255.0 - 0.5) / 0.5
   ```
6. Create a zero-filled `float32` array of shape `(3, 48, imgW)` and copy `resized_image` into `[:, :, 0:resized_w]`. Padded pixels on the right have value `0.0`.

### 3. Batch and Align Widths (`ToBatch`)

Source: [processors.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/inference/models/text_recognition/processors.py#L323-L359)

1. Find the maximum width across all images in the batch.
2. Right-pad any narrower image with `0.0` to match that maximum width.
3. Stack the batch into one `float32` tensor of shape `(N, 3, 48, W_batch)`.
4. For `batch_size=1` in [main.py](file:///home/nova/src/playground/python/main.py#L5), the tensor shape is `(1, 3, 48, W)` where `320 <= W <= 3200`.

### 4. Forward to ONNX Graph (`ONNXRuntimeRunner`)

Source: [onnxruntime_runner.py](file:///home/nova/src/playground/python/.venv/lib/python3.14/site-packages/paddlex/inference/models/runners/onnxruntime_runner.py#L94-L117)

1. Ensure the tensor is C-contiguous with `np.ascontiguousarray`.
2. Pass the `float32` `(N, 3, 48, W)` BGR tensor directly to `session.run(...)` with no further image transforms.

## C++ implementation (ppcpp)

Implemented in `src/text_recognition/`:

- `include/text_recognition/pp_ocrv6.hpp`: `ppcpp::PPOCRv6Preprocessor` and
  `ppcpp::PPOCRv6TextRecognition`.
- `src/pp_ocrv6_preprocessor.cpp`: `resize_norm_img`, `to_batch`, and
  `preprocess` mirror the steps above (height 48, BGR, `[-1, 1]` normalization,
  CHW layout, right-padding to the batch max width).
- `src/pp_ocrv6.cpp`: loads `inference.yml`, runs `ONNXSession`, and performs
  greedy CTC decoding on the `[N, T, V]` output.
