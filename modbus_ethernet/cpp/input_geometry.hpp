#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace jelly {
// cap=0: fit. cap=1: pad. Otherwise use fixed scale up to the canvas limit.
inline std::pair<int,int> input_size(int w, int h, int width, int height, double cap) {
    if (std::min({w, h, width, height}) <= 0 || !std::isfinite(cap) || cap < 0)
        throw std::invalid_argument("invalid model input geometry");
    double s = std::min(double(width)/w, double(height)/h);
    if (cap > 0) s = std::min(s, cap);
    return {std::clamp(int(std::nearbyint(w*s)), 1, width),
            std::clamp(int(std::nearbyint(h*s)), 1, height)};
}

inline int foreground_area(const uint8_t* pixels, int w, int h, std::size_t stride) {
    int count = 0;
    for (int y=0; y<h; ++y) {
        const uint8_t* p = pixels + y*stride;
        for (int x=0; x<w; ++x, p+=3)
            count += (p[0] | p[1] | p[2]) != 0;
    }
    return count;
}
}
