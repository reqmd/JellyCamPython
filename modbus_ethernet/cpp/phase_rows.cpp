// Jelly 4, chronological BGR8. Caller owns a private, tightly packed copy.
#include <algorithm>
#include <cmath>
#include <cstdint>

using U8 = std::uint8_t;

static void interpolate(U8* data, int w, int y) {
    U8* g = data + 1;
    const int first = y & 1;
    for (int x = first + 1; x < w - 1; x += 2)
        g[3*x] = (int(g[3*x-3]) + g[3*x+3] + 1) >> 1;
    if (first) g[0] = g[3];
    else g[3*w-3] = g[3*w-6];
}

static bool mean(const U8* p, int l, int r, double* out) {
    int b = 0, g = 0, red = 0, lo = 255, hi = 0;
    for (int i = 3*l; i < 3*r; i += 3) {
        b += p[i];
        int v = p[i+1];
        g += v;
        red += p[i+2];
        lo = std::min(lo,v);
        hi = std::max(hi,v);
    }
    const double n = r-l;
    out[0] = b/n;
    out[1] = g/n;
    out[2] = red/n;
    return hi-lo <= 32;
}

static void add(U8* p, int w, int b, int g, int r) {
    for (int i = 0; i < w*3; i += 3) {
        p[i]   = std::clamp(p[i]+b,   0, 255);
        p[i+1] = std::clamp(p[i+1]+g, 0, 255);
        p[i+2] = std::clamp(p[i+2]+r, 0, 255);
    }
}

extern "C" int jelly_phase_rows_v1(U8* p, int n, int w, int h,
        int l1, int r1, int l2, int r2, double limit, double tol, int green) {
    int accepted = 0;
    for (int y = 0; y < n; y += 2, p += 6*w) {
        U8* q = p + 3*w;
        if (y%h != 0) interpolate(p,w,0);
        if (y%h != h-2) interpolate(q,w,1);
        double a[3], b[3], c[3], d[3];
        if (!mean(p,l1,r1,a) || !mean(q,l1,r1,b) ||
            !mean(p,l2,r2,c) || !mean(q,l2,r2,d)) continue;
        int offset[3] = {};
        bool ok = true;
        for (int k = 0; k < 3; ++k) {
            if (green && k != 1) continue;
            double left = a[k]-b[k], right = c[k]-d[k];
            if (std::abs(left-right) > tol ||
                std::max(std::abs(left),std::abs(right)) > 2*limit) {
                ok = false;
                break;
            }
            offset[k] = int(std::nearbyint((left+right)*0.25));
        }
        if (!ok) continue;
        ++accepted;
        if (offset[0] || offset[1] || offset[2]) {
            add(p,w,-offset[0],-offset[1],-offset[2]);
            add(q,w, offset[0], offset[1], offset[2]);
        }
    }
    return accepted;
}

// Output BGR8. Offsets are source coordinates in 1/32 px, relative to G.
// Source rows may include the end of the previous block. No state in the DLL.
namespace {
struct Shift {
    int x, y, fx, fy;
    Shift(int dx, int dy) : x((dx + 128) / 32 - 4), y((dy + 128) / 32 - 4),
                            fx(dx - x*32), fy(dy - y*32) {}
};

void align_plane(const U8* src, U8* dst, int w, int rows, int at, Shift s) {
    const int stride = w * 3;
    const U8* a = src + std::clamp(at + s.y, 0, rows-1) * stride;
    const U8* b = src + std::clamp(at + s.y + 1, 0, rows-1) * stride;
    const int left = std::max(0, -s.x);
    const int right = std::min(w, w-1-s.x);
    auto edge = [&](int i) {
        int k = 3 * std::clamp(i+s.x, 0, w-1);
        dst[3*i] = ((32-s.fy)*a[k] + s.fy*b[k] + 16) >> 5;
    };
    for (int i=0; i<left; ++i) edge(i);
    // A half pixel along one axis needs just two source bytes.
    if ((s.fx == 16 && !s.fy) || (!s.fx && s.fy == 16)) {
        const U8* other = s.fx ? a+3 : b;
        for (int i=left; i<right; ++i) {
            const int k = 3*(i+s.x);
            dst[3*i] = (a[k] + other[k] + 1) >> 1;
        }
    } else {
        for (int i=left; i<right; ++i) {
            const int k = 3*(i+s.x);
            const int top = (32-s.fx)*a[k] + s.fx*a[k+3];
            const int bottom = (32-s.fx)*b[k] + s.fx*b[k+3];
            dst[3*i] = ((32-s.fy)*top + s.fy*bottom + 512) >> 10;
        }
    }
    for (int i=right; i<w; ++i) edge(i);
}
}

extern "C" int jelly_align_output_v1(const U8* src, U8* dst, int w, int rows,
        int start, int n, int rx, int ry, int bx, int by) {
    if (!src || !dst || w < 5 || w > 32768 || rows <= 0 || n <= 0 ||
        start < 0 || start > rows-n || rows > 2147483647/(3*w)) return -1;
    for (int d : {rx,ry,bx,by}) if (d < -128 || d > 128) return -1;
    Shift red(rx, ry), blue(bx, by);
    for (int j=0; j<n; ++j, dst+=3*w) {
        const int at = start+j;
        const U8* center = src + at*3*w;
        for (int i=0; i<w; ++i) dst[3*i+1] = center[3*i+1];
        align_plane(src, dst, w, rows, at, blue);
        align_plane(src+2, dst+2, w, rows, at, red);
    }
    return 0;
}
