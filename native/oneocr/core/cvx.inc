// oneocr_core: OpenCV 8-bit operations the improved modes need (M2b): cv::resize INTER_AREA and INTER_CUBIC on
// RGB uint8, Otsu's threshold. INTER_LINEAR is oneocr_native's cv_resize_u8. Part of oneocr_core.cpp.

// cv::resize(src, dst, (dw, dh), interpolation=INTER_AREA), 8-bit, cn channels, both scales >= 1 (as every caller
// uses it: a shrink). OpenCV's resizeAreaFast_ (integer scales; 2 x 2: (a + b + c + d + 2) >> 2) and resizeArea_
// (float sums, saturate_cast<uchar>: round to nearest even). False for a growing side.
static bool cv_resize_area_u8(const u8* src, int sw, int sh, int cn, u8* dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, (size_t)sw * sh * cn);
        return true;
    }
    double inv_x = (double)dw / sw, inv_y = (double)dh / sh;
    double scale_x = 1. / inv_x, scale_y = 1. / inv_y;
    if (!(scale_x >= 1 && scale_y >= 1)) return false;
    int isx = cv_round(scale_x), isy = cv_round(scale_y);
    bool fast = std::fabs(scale_x - isx) < DBL_EPSILON && std::fabs(scale_y - isy) < DBL_EPSILON;
    if (fast && isx == 2 && isy == 2) {
        cv_resize_u8(src, sw, sh, cn, dst, dw, dh);  // (the same 2 x 2 path)
        return true;
    }
    if (fast) {
        int area = isx * isy;
        float scale = 1.f / (float)area;
        std::vector<int> ofs(area);
        for (int sy = 0, k = 0; sy < isy; sy++)
            for (int sx = 0; sx < isx; sx++) ofs[k++] = sy * sw * cn + sx * cn;
        int dwidth = dw * cn, swidth = sw * cn, dwidth1 = (sw / isx) * cn;
        std::vector<int> xofs(dwidth);
        for (int dx = 0; dx < dw; dx++)
            for (int k = 0; k < cn; k++) xofs[dx * cn + k] = isx * dx * cn + k;
        for (int dy = 0; dy < dh; dy++) {
            u8* D = dst + (size_t)dy * dwidth;
            int sy0 = dy * isy;
            int w = sy0 + isy <= sh ? dwidth1 : 0;
            if (sy0 >= sh) {
                std::memset(D, 0, (size_t)dwidth);
                continue;
            }
            const u8* S = src + (size_t)sy0 * swidth;
            int dx = 0;
            for (; dx < w; dx++) {
                const u8* p = S + xofs[dx];
                int sum = 0, k = 0;
                for (; k <= area - 4; k += 4) sum += p[ofs[k]] + p[ofs[k + 1]] + p[ofs[k + 2]] + p[ofs[k + 3]];
                for (; k < area; k++) sum += p[ofs[k]];
                D[dx] = sat_u8(cv_roundf((float)sum * scale));
            }
            for (; dx < dwidth; dx++) {
                int sum = 0, count = 0, sx0 = xofs[dx];
                if (sx0 >= swidth) D[dx] = 0;
                for (int sy = 0; sy < isy; sy++) {
                    if (sy0 + sy >= sh) break;
                    const u8* Sr = src + (size_t)(sy0 + sy) * swidth;
                    for (int sx = 0; sx < isx * cn; sx += cn) {
                        if (sx0 + sx >= swidth) break;
                        sum += Sr[sx0 + sx];
                        count++;
                    }
                }
                D[dx] = sat_u8(cv_roundf((float)sum / (float)count));
            }
        }
        return true;
    }
    struct DA {
        int si, di;
        float alpha;
    };
    auto tab = [](int ssize, int dsize, int cn_, double scale, std::vector<DA>& t) {
        t.clear();
        for (int dx = 0; dx < dsize; dx++) {
            double fsx1 = dx * scale;
            double fsx2 = fsx1 + scale;
            double cellWidth = std::min(scale, ssize - fsx1);
            int sx1 = (int)std::ceil(fsx1), sx2 = (int)std::floor(fsx2);
            sx2 = std::min(sx2, ssize - 1);
            sx1 = std::min(sx1, sx2);
            if (sx1 - fsx1 > 1e-3) t.push_back({(sx1 - 1) * cn_, dx * cn_, (float)((sx1 - fsx1) / cellWidth)});
            for (int sx = sx1; sx < sx2; sx++) t.push_back({sx * cn_, dx * cn_, float(1.0 / cellWidth)});
            if (fsx2 - sx2 > 1e-3)
                t.push_back({sx2 * cn_, dx * cn_, (float)(std::min(std::min(fsx2 - sx2, 1.), cellWidth) / cellWidth)});
        }
    };
    std::vector<DA> xt, yt;
    tab(sw, dw, cn, scale_x, xt);
    tab(sh, dh, 1, scale_y, yt);
    int dwidth = dw * cn;
    std::vector<float> buf(dwidth), sum(dwidth, 0.f);
    auto emit = [&](int dy) {
        u8* D = dst + (size_t)dy * dwidth;
        for (int x = 0; x < dwidth; x++) D[x] = sat_u8(cv_roundf(sum[x]));
    };
    if (yt.empty()) return true;
    int prev_dy = yt[0].di;
    for (size_t j = 0; j < yt.size(); j++) {
        float beta = yt[j].alpha;
        int dy = yt[j].di, sy = yt[j].si;
        const u8* Sr = src + (size_t)sy * sw * cn;
        std::fill(buf.begin(), buf.end(), 0.f);
        for (const DA& d : xt) {
            int sxn = d.si, dxn = d.di;
            float alpha = d.alpha;
            for (int k = 0; k < cn; k++) buf[dxn + k] = buf[dxn + k] + (float)Sr[sxn + k] * alpha;
        }
        if (dy != prev_dy) {
            emit(prev_dy);
            for (int dx = 0; dx < dwidth; dx++) sum[dx] = beta * buf[dx];
            prev_dy = dy;
        } else {
            for (int dx = 0; dx < dwidth; dx++) sum[dx] = sum[dx] + beta * buf[dx];
        }
    }
    emit(prev_dy);
    return true;
}

// OpenCV's interpolateCubic (A = -0.75)
// Keys' cubic weights (A = -0.75) at fractional offset x, computed in double and stored as float
static void cv_cubic_coeffs(double x, float* c) {
    const double A = -0.75;
    double c0 = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    double c1 = ((A + 2) * x - (A + 3)) * x * x + 1;
    double c2 = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    c[0] = (float)c0, c[1] = (float)c1, c[2] = (float)c2, c[3] = (float)(1 - c0 - c1 - c2);
}

// cv::resize(src, dst, (dw, dh), interpolation=INTER_CUBIC), 8-bit, cn channels: a model of what cv2 5.1 computes on
// x86-64, where it calls Intel IPP's cubic resize (closed source; with IPP off cv2 uses OpenCV's 11-bit fixed point,
// another image). Weights in double from the double source position, stored as float; horizontal then vertical sums
// of the four products in order (float); edge pixels repeated; rounded to nearest even. Same image as cv2 for ~99 %
// of random images, the others differ by one level in a few pixels (research/port/M2B_MODES.md). Only crop mode's
// EXPERIMENTAL fallback uses it.
static void cv_resize_cubic_u8(const u8* src, int sw, int sh, int cn, u8* dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, (size_t)sw * sh * cn);
        return;
    }
    double scale_x = (double)sw / dw, scale_y = (double)sh / dh;
    auto taps = [](int s, int d, double scale, std::vector<int>& idx, std::vector<float>& w) {
        idx.resize((size_t)d * 4), w.resize((size_t)d * 4);
        for (int i = 0; i < d; i++) {
            double f = (i + 0.5) * scale - 0.5;
            int sx = (int)std::floor(f);
            cv_cubic_coeffs(f - sx, &w[(size_t)i * 4]);
            for (int k = 0; k < 4; k++) idx[(size_t)i * 4 + k] = std::min(std::max(sx - 1 + k, 0), s - 1);
        }
    };
    std::vector<int> xi, yi;
    std::vector<float> xa, ya;
    taps(sw, dw, scale_x, xi, xa);
    taps(sh, dh, scale_y, yi, ya);
    std::vector<float> hr((size_t)sh * dw * cn);
    for (int y = 0; y < sh; y++) {
        const u8* S = src + (size_t)y * sw * cn;
        float* D = &hr[(size_t)y * dw * cn];
        for (int x = 0; x < dw; x++) {
            const int* ix = &xi[(size_t)x * 4];
            const float* a = &xa[(size_t)x * 4];
            for (int c = 0; c < cn; c++) {
                float v = (float)S[ix[0] * cn + c] * a[0];
                v = v + (float)S[ix[1] * cn + c] * a[1];
                v = v + (float)S[ix[2] * cn + c] * a[2];
                v = v + (float)S[ix[3] * cn + c] * a[3];
                D[x * cn + c] = v;
            }
        }
    }
    int W = dw * cn;
    for (int y = 0; y < dh; y++) {
        const int* iy = &yi[(size_t)y * 4];
        const float* b = &ya[(size_t)y * 4];
        const float *R0 = &hr[(size_t)iy[0] * W], *R1 = &hr[(size_t)iy[1] * W], *R2 = &hr[(size_t)iy[2] * W],
                    *R3 = &hr[(size_t)iy[3] * W];
        u8* D = dst + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            float t = R0[x] * b[0];
            t = t + R1[x] * b[1];
            t = t + R2[x] * b[2];
            t = t + R3[x] * b[3];
            D[x] = sat_u8(cv_roundf(t));
        }
    }
}

// cv::threshold(gray, 0, 255, THRESH_BINARY | THRESH_OTSU)'s threshold (getThreshVal_Otsu, OpenCV's C code). The
// x86-64 OpenCV build asks IPP instead, which picks another level only for exactly tied histograms (3 in 3000
// synthetic three-level images, none in natural ones; research/port/M2B_MODES.md).
static int cv_otsu_u8(const u8* g, size_t n) {
    if (n == 0) return 0;
    int h[256] = {0};
    for (size_t i = 0; i < n; i++) h[g[i]]++;
    double mu = 0, scale = 1. / (double)n;
    for (int i = 0; i < 256; i++) mu += i * (double)h[i];
    mu *= scale;
    double mu1 = 0, q1 = 0, max_sigma = 0, max_val = 0;
    for (int i = 0; i < 256; i++) {
        double p_i = h[i] * scale, q2, mu2, sigma;
        mu1 *= q1;
        q1 += p_i;
        q2 = 1. - q1;
        if (std::min(q1, q2) < FLT_EPSILON || std::max(q1, q2) > 1. - FLT_EPSILON) continue;
        mu1 = (mu1 + i * p_i) / q1;
        mu2 = (mu - q1 * mu1) / q2;
        sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2);
        if (sigma > max_sigma) max_sigma = sigma, max_val = i;
    }
    return (int)max_val;
}

enum { CV_INTER_LINEAR = 1, CV_INTER_CUBIC = 2, CV_INTER_AREA = 3 };

// cv::resize of an RGB uint8 image; false when the case is not ported (INTER_AREA growing)
static bool cv_resize_rgb(const u8* src, int sw, int sh, u8* dst, int dw, int dh, int interp) {
    if (interp == CV_INTER_LINEAR) {
        cv_resize_u8(src, sw, sh, 3, dst, dw, dh);
        return true;
    }
    if (interp == CV_INTER_CUBIC) {
        cv_resize_cubic_u8(src, sw, sh, 3, dst, dw, dh);
        return true;
    }
    return cv_resize_area_u8(src, sw, sh, 3, dst, dw, dh);
}
