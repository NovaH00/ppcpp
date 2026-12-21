#pragma once

#include <vector>
#include <opencv2/core.hpp>

#include <ppcpp/text_detection/pp_ocrv6.hpp>

namespace ppcpp {

// Converts a DB probability map (H, W) into text boxes in the original image
// coordinate space.
[[nodiscard]]
std::vector<DetectedTextBox> db_postprocess(
    const float* prob_map,
    int map_h,
    int map_w,
    const DetectionConfig& config,
    int src_h,
    int src_w
);

} // namespace ppcpp
