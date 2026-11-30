#pragma once

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace jelly {
inline void prepare_rgb(const cv::Mat& bgr, cv::Mat& rgb) {
    const double scale = std::min(static_cast<double>(rgb.cols) / bgr.cols,
                                  static_cast<double>(rgb.rows) / bgr.rows);
    // Python round() uses ties to even, matching nearbyint in the default mode.
    const int w = std::clamp(static_cast<int>(std::nearbyint(bgr.cols * scale)), 1, rgb.cols);
    const int h = std::clamp(static_cast<int>(std::nearbyint(bgr.rows * scale)), 1, rgb.rows);
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    rgb.setTo(cv::Scalar(0, 0, 0));
    cv::Mat center = rgb(cv::Rect((rgb.cols - w) / 2, (rgb.rows - h) / 2, w, h));
    cv::cvtColor(resized, center, cv::COLOR_BGR2RGB);
}
}  // namespace jelly
