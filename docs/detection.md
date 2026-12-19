# PP-OCRv6 Text Detection (ONNX) Documentation

This document describes how `TextDetection(model_name="PP-OCRv6_medium_det", engine="onnxruntime")` works in PaddleOCR/PaddleX: model files, preprocessing, ONNX I/O, and DB postprocessing.

For recognition, see [tokenize_text_recognition.md](tokenize_text_recognition.md) and [preprocess_text_recognition.md](preprocess_text_recognition.md).

## TL;DR Pipeline

1. Read the image with OpenCV in **BGR**, `HWC`, `uint8`.
2. Resize with `limit_side_len=960`, `limit_type="max"`, then round both dimensions to a multiple of 32.
3. Normalize each channel with ImageNet mean/std and scale `1/255`.
4. Convert `HWC -> CHW`, stack to batch `(N, 3, H, W)` `float32`.
5. Run ONNX input `x`, producing `fetch_name_0` with shape `(N, 1, H, W)` and sigmoid probability values.
6. Postprocess with `DBPostProcess`:
   - Threshold probability map at `0.2`
   - Find contours
   - Filter by minimum size and box score (`0.45` medium/small, `0.4` tiny)
   - Unclip/expand each contour by `unclip_ratio=1.4`
   - Fit a minimum-area quad
   - Scale coordinates back to the original image
7. Output `dt_polys` (`int16`, shape `(M, 4, 2)` per image) and `dt_scores` (float list per image).

## Model Package

`main.py`-style usage with `model_name="PP-OCRv6_medium_det"` and `engine="onnxruntime"` downloads the official ONNX repo:

- Repo: `PaddlePaddle/PP-OCRv6_medium_det_onnx`
- Files:
  - `inference.onnx` (62,032,837 bytes)
  - `inference.yml` (preprocess/postprocess config)
  - `inference.json` (Paddle PIR graph description; unused by ONNX Runtime)
  - `README.md`

PaddleX caches models under:

```text
~/.paddlex/official_models/PP-OCRv6_medium_det_onnx/
```

Inspection of the ONNX graph:

```text
Input:
  name: x
  shape: [N, 3, H, W]       # dynamic batch and spatial dims, float32

Output:
  name: fetch_name_0
  shape: [N, 1, H, W]       # float32 probabilities in [0, 1]
```

The final ONNX op is `Sigmoid`, so the output is already a probability map. No extra sigmoid is needed.

## `inference.yml` for PP-OCRv6_medium_det

```yaml
Global:
  model_name: PP-OCRv6_medium_det

Hpi:
  backend_configs:
    paddle_infer:
      trt_dynamic_shapes:
        x:
        - [1, 3, 32, 32]      # min
        - [1, 3, 736, 736]    # opt
        - [1, 3, 4000, 4000]  # max
    tensorrt:
      dynamic_shapes: same as above

PostProcess:
  name: DBPostProcess
  thresh: 0.2
  box_thresh: 0.45
  unclip_ratio: 1.4
  max_candidates: 3000

PreProcess:
  transform_ops:
  - DecodeImage:
      channel_first: false
      img_mode: BGR
  - DetLabelEncode: null
  - DetResizeForTest: null
  - NormalizeImage:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
      scale: 1./255.
      order: hwc
  - ToCHWImage: null
  - KeepKeys:
      keep_keys: [image, shape, polys, ignore_tags]
```

### Fields that matter for inference

| Field | Value | Notes |
|---|---|---|
| `DecodeImage.img_mode` | `BGR` | Model expects BGR input |
| `DecodeImage.channel_first` | `false` | Input starts HWC |
| `DetResizeForTest` | `null` | Values come from PaddleX defaults |
| `NormalizeImage.scale` | `1/255` | Applied before mean/std |
| `NormalizeImage.mean` | `[0.485, 0.456, 0.406]` | Applied to BGR channels in this order |
| `NormalizeImage.std` | `[0.229, 0.224, 0.225]` | Applied to BGR channels in this order |
| `NormalizeImage.order` | `hwc` | No transpose inside normalize; `ToCHWImage` does it later |
| `PostProcess.name` | `DBPostProcess` | Differentiable Binarization postprocess |
| `PostProcess.thresh` | `0.2` | Binary text-pixel threshold |
| `PostProcess.box_thresh` | `0.45` (tiny: `0.4`) | Minimum average box score |
| `PostProcess.unclip_ratio` | `1.4` | Polygon expansion factor |
| `PostProcess.max_candidates` | `3000` | Max contours processed |

### Values resolved in code, not in YAML

For all PP-OCRv6 detection models (`PP-OCRv6_medium_det`, `PP-OCRv6_small_det`, `PP-OCRv6_tiny_det`), PaddleX resolves `DetResizeForTest: null` using:

- `limit_side_len = 960`
- `limit_type = "max"`
- `max_side_limit = 4000`

For older/non-v6 detection models, PaddleX defaults to `limit_side_len = 736`, `limit_type = "min"`.

Other hardcoded DB postprocess defaults when omitted from YAML:

- `min_size = 3`
- `box_type = "quad"`
- `score_mode = "fast"`
- `use_dilation = false`

The following `PreProcess` ops are no-ops for inference:

- `DetLabelEncode`: training labels only
- `KeepKeys`: training/eval batching only

`Hpi` is optional TensorRT/Paddle optimization metadata and is not needed for ONNX Runtime.

## Preprocessing Pipeline

Code path:

- `TextDetection` -> `TextDetRunnerPredictor`
- `paddlex/inference/models/text_detection/predictor.py`
- `paddlex/inference/models/text_detection/processors.py`

### 1. Decode Image

- Read with OpenCV using BGR.
- Input is `uint8`, HWC, BGR.
- If input is already an ndarray, PaddleX treats it as BGR unless explicitly converted.
- `DecodeImage.img_mode = BGR` overrides the predictor's initial RGB reader.

### 2. Resize (`DetResizeForTest`)

For PP-OCRv6 detection, `limit_side_len=960`, `limit_type="max"`, `max_side_limit=4000`, `resize_type=0`.

Given working image dimensions `h, w`:

1. Very small image padding:
   ```python
   if h + w < 64:
       pad to max(32, h) x max(32, w) with 0
   ```
   The saved original `src_h, src_w` for coordinate scaling are captured before this padding.

2. Compute ratio for `limit_type="max"`:
   ```python
   if max(h, w) > 960:
       ratio = 960.0 / max(h, w)
   else:
       ratio = 1.0
   ```
   This means small images are **not upscaled**; large images are downscaled so the longest side is at most 960.

3. Apply ratio:
   ```python
   resize_h = int(h * ratio)
   resize_w = int(w * ratio)
   ```

4. Cap by `max_side_limit=4000`:
   ```python
   if max(resize_h, resize_w) > 4000:
       ratio = 4000.0 / max(resize_h, resize_w)
       resize_h = int(resize_h * ratio)
       resize_w = int(resize_w * ratio)
   ```

5. Round to multiple of 32:
   ```python
   resize_h = max(int(round(resize_h / 32) * 32), 32)
   resize_w = max(int(round(resize_w / 32) * 32), 32)
   ```

6. Resize with OpenCV (`cv2.resize`, default bilinear) to `(resize_w, resize_h)`.
   - If the rounded size equals the original size, the image is returned unchanged.

7. Save scaling information:
   ```python
   img_shape = [src_h, src_w, resize_h / h, resize_w / w]
   ```

In practice for PP-OCRv6 detection:

- Resized `H` and `W` are multiples of 32, at least 32.
- With `limit_type="max"` and `limit_side_len=960`, the largest side is normally at most 960 after rounding.
- Small images are not upscaled, but their dimensions are still rounded to multiples of 32.

### 3. Normalize (`NormalizeImage`)

For BGR image, HWC uint8:

```python
for c in range(3):
    channel = channel.astype(float32)
    channel *= scale / std[c]
    channel += -mean[c] / std[c]
```

Equivalent to:

```text
normalized[c] = (pixel[c] / 255.0 - mean[c]) / std[c]
```

with:

```text
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

Important: because the image is BGR, channel 0 (`B`) uses `mean[0]=0.485`, channel 1 (`G`) uses `0.456`, channel 2 (`R`) uses `0.406`. This is what PaddleX actually does; it does not swap mean/std to RGB order.

If the image has 4 channels, PaddleX converts RGBA to RGB first. Normal detection input is 3-channel BGR.

### 4. To CHW (`ToCHWImage`)

```python
image = image.transpose(2, 0, 1)   # HWC -> CHW
```

### 5. Batch (`ToBatch`)

For text detection, PaddleX's common `ToBatch` simply does:

```python
np.stack(imgs, axis=0).astype(np.float32)
```

Unlike recognition preprocessing, detection `ToBatch` does **not** pad images to equal width. Therefore images in the same batch must have the same resized `(H, W)`. Use `batch_size=1`, or group images with identical resized shapes.

Final model input:

```text
x: float32, shape [N, 3, H, W], NCHW
```

## ONNX Runtime Execution

Example shape expectations:

```text
input  x:            [N, 3, H, W]
output fetch_name_0: [N, 1, H, W]
```

For each image in the batch, the output is a single-channel probability map with the same spatial size as the resized input.

## Postprocessing (`DBPostProcess`)

DB = Differentiable Binarization. The model predicts a text probability map; postprocessing turns it into polygons in original image coordinates.

### Parameters

From `inference.yml`:

```text
thresh         = 0.2
box_thresh     = 0.45   # medium/small; tiny = 0.4
unclip_ratio   = 1.4
max_candidates = 3000
```

Hardcoded defaults:

```text
min_size    = 3
score_mode  = "fast"
box_type    = "quad"
use_dilation = false
```

### Step-by-step

For each probability map `pred` of shape `(H, W)`:

1. Threshold:
   ```python
   segmentation = pred > thresh
   ```
   Strict greater-than.

2. Optional dilation:
   - `use_dilation=false` for PP-OCRv6, so skipped.

3. Find contours:
   ```python
   contours = cv2.findContours(
       (segmentation * 255).astype(uint8),
       cv2.RETR_LIST,
       cv2.CHAIN_APPROX_SIMPLE,
   )
   ```
   Only the first `max_candidates` contours are considered.

4. For each contour:
   - Compute minimum-area rotated rectangle using `cv2.minAreaRect`.
   - Get 4 corner points, sort and order them clockwise starting from top-left:
     `[top-left, top-right, bottom-right, bottom-left]`.
   - Compute shortest side length `sside`.
   - If `sside < 3`, skip.

5. Compute box score:
   - Fill a mask with the 4-point polygon.
   - Average the probability map values under the polygon.
   - If `score < box_thresh`, skip.
   - `score_mode="fast"` uses the bounding rectangle region mask; `slow` would fill the exact contour.

6. Expand/unclip the polygon:
   ```python
   area = cv2.contourArea(box)
   length = cv2.arcLength(box, True)
   distance = area * unclip_ratio / length
   ```
   Use `pyclipper.PyclipperOffset` with:
   - `JT_ROUND`
   - `ET_CLOSEDPOLYGON`
   - expansion distance = `distance`

7. Fit a minimum-area quad to the expanded polygon.
   - If shortest side after expansion is `< min_size + 2` (i.e. `< 5`), skip.

8. Scale coordinates to original image space:
   ```python
   width_scale  = src_w / pred_w
   height_scale = src_h / pred_h
   x = clamp(round(x * width_scale), 0, src_w)
   y = clamp(round(y * height_scale), 0, src_h)
   ```
   Here `src_w, src_h` are the original input image dimensions and `pred_w, pred_h` are the probability map dimensions.

9. Append polygon as `int16` array of shape `(4, 2)` and its score.

### Output

For each image, PaddleX returns:

- `dt_polys`: `np.ndarray` of shape `(M, 4, 2)`, dtype `int16`
  - `M` = number of detected quads
  - Each quad is 4 corner points `[top-left, top-right, bottom-right, bottom-left]`
  - Coordinates are in original input image pixel space
- `dt_scores`: list of `M` float scores

If no boxes are found:

- `dt_polys` is an empty array
- `dt_scores` is an empty list

## Differences Across PP-OCRv6 Detection Models

For `PP-OCRv6_medium_det`, `PP-OCRv6_small_det`, and `PP-OCRv6_tiny_det`:

Same:

- `PreProcess` completely identical
- Runtime resize defaults: `960`, `"max"`, max side `4000`
- `thresh = 0.2`
- `unclip_ratio = 1.4`
- `max_candidates = 3000`
- ONNX input/output names and shapes
- HPI dynamic shape ranges

Different:

- `box_thresh`:
  - medium: `0.45`
  - small: `0.45`
  - tiny: `0.4`

So `box_thresh` must be loaded from `inference.yml` if you want exact PaddleX behavior across all v6 detection variants.

## Minimal Detection Config Attributes

Attributes that can be hardcoded for PP-OCRv6 detection ONNX inference:

```text
img_mode           = "BGR"
limit_side_len     = 960
limit_type         = "max"
max_side_limit     = 4000
normalize_mean     = [0.485, 0.456, 0.406]
normalize_std      = [0.229, 0.224, 0.225]
normalize_scale    = 1/255
normalize_order    = "hwc"
postprocess_name   = "DBPostProcess"
min_size           = 3
score_mode         = "fast"
box_type           = "quad"
use_dilation       = false
```

Attributes to load from `inference.yml`:

```text
thresh
box_thresh
unclip_ratio
max_candidates
```

If you want to be robust across future model versions, also load/assert `DecodeImage.img_mode`, `NormalizeImage` mean/std/scale, and the `DetResizeForTest` overrides.

## Porting Caveats (C++ / ONNX Runtime)

1. Keep BGR channel order from OpenCV.
2. Apply normalization with BGR channel order exactly as written:
   - B uses `0.485/0.229`
   - G uses `0.456/0.224`
   - R uses `0.406/0.225`
3. Do not add extra padding; detection batching expects equal shapes.
4. Python's `round()` uses banker's rounding; C++ `std::round` rounds half away from zero. This can occasionally change a dimension by 32 for exact `.5` cases. If exact parity matters, implement Python-style round-to-even or use the original Python runtime.
5. `box_thresh` comparison keeps boxes with `score >= box_thresh`; `thresh` uses strict `pred > thresh`.
6. The model output is already sigmoid-activated; do not apply sigmoid again.
7. Scale polygon coordinates by `original_size / probability_map_size`, then clamp and round to integer pixel coordinates.

## C++ implementation (ppcpp)

The detection pipeline is implemented in `src/text_detection/`:

- `include/text_detection/text_detection.hpp`: public `ppcpp::TextDetection`
  interface, `DetectionResult`, `DetectedTextBox`, and `ImagePoint`.
- `include/text_detection/pp_ocrv6.hpp`: `ppcpp::PPOCRv6TDVariant`,
  `DetectionConfig`, `DetectionInput`, `PPOCRv6DetectionPreprocessor`, and
  `PPOCRv6TextDetection`.
- `src/pp_ocrv6.cpp`: model path resolution, `inference.yml` loading and
  preprocessing (resize/round/pad/normalize/CHW) plus ONNX inference.
- `src/db_postprocess.cpp`: DB postprocessing (threshold, contours,
  `minAreaRect`, box score, unclip, scale back to source coordinates).

C++ port notes:

- Contours are reduced with `cv::minAreaRect`, and since the resulting box is
  always a rotated rectangle (`box_type = "quad"`), unclipping is implemented
  by expanding the rotated rectangle by `2 * distance` on both sides instead of
  using `pyclipper`. Refitting via `minAreaRect` is equivalent for that shape.
- `NormalizeImage.scale` is parsed leniently because PP-OCRv6 `inference.yml`
  uses the fraction string `1./255.`, which yaml-cpp cannot read as a double;
  the code falls back to the default `1/255`.
- Batching in `PPOCRv6TextDetection::predict(vector<Mat>)` runs images one at a
  time, since detection preprocessing does not width-pad.
- Output boxes use floating-point original-image coordinates (clamped and
  rounded to pixels) in the public `DetectedTextBox` struct.
