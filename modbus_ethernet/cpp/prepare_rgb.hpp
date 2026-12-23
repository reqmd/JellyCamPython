#pragma once

#include <opencv2/imgproc.hpp>
#include "input_geometry.hpp"
#include <cmath>

namespace jelly {
inline void prepare_rgb(const cv::Mat& bgr, cv::Mat& rgb, double cap = 0.0) {
    const auto [w,h] = input_size(bgr.cols, bgr.rows, rgb.cols, rgb.rows, cap);
    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    rgb.setTo(cv::Scalar(0, 0, 0));
    cv::Mat center = rgb(cv::Rect((rgb.cols - w) / 2, (rgb.rows - h) / 2, w, h));
    cv::cvtColor(resized, center, cv::COLOR_BGR2RGB);
}
}  // namespace jelly
