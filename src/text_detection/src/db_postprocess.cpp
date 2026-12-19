#include "db_postprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/geometry.hpp>

namespace ppcpp {

namespace {

using Quad = std::array<cv::Point2f, 4>;

// Orders 4 points clockwise starting from the top-left point.
Quad order_quad(const Quad& pts) {
    cv::Point2f center{0.0f, 0.0f};
    for (const auto& p : pts) {
        center += p;
    }
    center *= 0.25f;

    Quad sorted = pts;
    std::sort(sorted.begin(), sorted.end(), [&](const cv::Point2f& a, const cv::Point2f& b) {
        return std::atan2(a.y - center.y, a.x - center.x) <
               std::atan2(b.y - center.y, b.x - center.x);
    });

    // Rotate so the top-left corner (minimum x + y) comes first.
    std::size_t tl_index = 0;
    float min_sum = sorted[0].x + sorted[0].y;
    for (std::size_t i = 1; i < sorted.size(); ++i) {
        const float s = sorted[i].x + sorted[i].y;
        if (s < min_sum) {
            min_sum = s;
            tl_index = i;
        }
    }

    Quad ordered;
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        ordered[i] = sorted[(tl_index + i) % sorted.size()];
    }
    return ordered;
}

float shortest_side(const Quad& q) {
    float best = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < q.size(); ++i) {
        const cv::Point2f d = q[(i + 1) % q.size()] - q[i];
        best = std::min(best, static_cast<float>(cv::norm(d)));
    }
    return best;
}

Quad rotated_rect_quad(const cv::RotatedRect& rect) {
    std::array<cv::Point2f, 4> pts;
    cv::Point2f raw[4];
    rect.points(raw);
    for (int i = 0; i < 4; ++i) {
        pts[i] = raw[i];
    }
    return order_quad(pts);
}

// Fast box score: mean probability under the box within its bounding rect.
double box_score_fast(
    const cv::Mat& prob,
    const Quad& quad
) {
    const int w = prob.cols;
    const int h = prob.rows;

    float xmin = quad[0].x;
    float ymin = quad[0].y;
    float xmax = xmin;
    float ymax = ymin;

    for (const auto& p : quad) {
        xmin = std::min(xmin, p.x);
        ymin = std::min(ymin, p.y);
        xmax = std::max(xmax, p.x);
        ymax = std::max(ymax, p.y);
    }

    const int x0 = std::clamp(static_cast<int>(std::floor(xmin)), 0, w - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(ymin)), 0, h - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(xmax)), 0, w);
    const int y1 = std::clamp(static_cast<int>(std::ceil(ymax)), 0, h);

    if (x1 <= x0 || y1 <= y0) {
        return 0.0;
    }

    const cv::Rect rect(x0, y0, x1 - x0, y1 - y0);
    cv::Mat mask(rect.size(), CV_8UC1, cv::Scalar(0));

    std::vector<cv::Point> poly;
    poly.reserve(quad.size());
    for (const auto& p : quad) {
        const int px = std::clamp(static_cast<int>(std::lround(p.x)) - x0, 0, rect.width);
        const int py = std::clamp(static_cast<int>(std::lround(p.y)) - y0, 0, rect.height);
        poly.emplace_back(px, py);
    }

    cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{poly}, cv::Scalar(255));
    return cv::mean(prob(rect), mask)[0];
}

} // namespace

std::vector<DetectedTextBox> db_postprocess(
    const float* prob_map,
    int map_h,
    int map_w,
    const DetectionConfig& config,
    int src_h,
    int src_w
) {
    if (prob_map == nullptr)
        throw std::invalid_argument("Probability map cannot be null");

    if (map_h <= 0 || map_w <= 0)
        throw std::invalid_argument("Probability map dimensions must be positive");

    // Non-mutating view of the model output.
    cv::Mat prob(map_h, map_w, CV_32F, const_cast<float*>(prob_map));

    cv::Mat binary;
    cv::compare(prob, config.thresh, binary, cv::CMP_GT);

    if (config.use_dilation) {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::dilate(binary, binary, kernel);
    }

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(
        binary,
        contours,
        hierarchy,
        cv::RETR_LIST,
        cv::CHAIN_APPROX_SIMPLE
    );

    const int candidate_count = std::min(
        static_cast<int>(contours.size()),
        config.max_candidates
    );

    const double scale_x = static_cast<double>(src_w) / static_cast<double>(map_w);
    const double scale_y = static_cast<double>(src_h) / static_cast<double>(map_h);

    std::vector<DetectedTextBox> results;
    results.reserve(static_cast<std::size_t>(candidate_count));

    for (int i = 0; i < candidate_count; ++i) {
        const cv::RotatedRect min_rect = cv::minAreaRect(contours[i]);
        const Quad corners = rotated_rect_quad(min_rect);

        if (shortest_side(corners) < static_cast<float>(config.min_size)) {
            continue;
        }

        const double score = box_score_fast(prob, corners);
        if (score < config.box_thresh) {
            continue;
        }

        // Unclip: expand the rotated rectangle (DB box_type="quad").
        const double area = cv::contourArea(
            std::vector<cv::Point2f>(corners.begin(), corners.end())
        );
        const double perimeter = cv::arcLength(
            std::vector<cv::Point2f>(corners.begin(), corners.end()),
            true
        );

        if (perimeter <= 0.0)
            continue;

        const double distance = area * config.unclip_ratio / perimeter;
        const cv::Size2f expanded_size(
            min_rect.size.width + static_cast<float>(2.0 * distance),
            min_rect.size.height + static_cast<float>(2.0 * distance)
        );

        if (std::min(expanded_size.width, expanded_size.height) <
            static_cast<float>(config.min_size + 2)) {
            continue;
        }

        const cv::RotatedRect expanded_rect(
            min_rect.center,
            expanded_size,
            min_rect.angle
        );
        const Quad expanded = rotated_rect_quad(expanded_rect);

        auto scale_point = [&](const cv::Point2f& p) -> ImagePoint {
            const float x = static_cast<float>(
                std::clamp(std::round(p.x * scale_x), 0.0, static_cast<double>(src_w))
            );
            const float y = static_cast<float>(
                std::clamp(std::round(p.y * scale_y), 0.0, static_cast<double>(src_h))
            );
            return ImagePoint{x, y};
        };

        // expanded order: TL, TR, BR, BL
        results.push_back(DetectedTextBox{
            scale_point(expanded[0]), // top_left
            scale_point(expanded[1]), // top_right
            scale_point(expanded[3]), // bottom_left
            scale_point(expanded[2]), // bottom_right
            static_cast<float>(score)
        });
    }

    return results;
}

} // namespace ppcpp
