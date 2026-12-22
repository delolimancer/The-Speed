// oneocr_core: numpy / Python / MSVC STL / OpenCV semantics the Python engine relies on, reproduced exactly.
// Part of oneocr_core.cpp.

// ------------------------------------------------------------------ numpy float32 exp (SIMD AVX2 / AVX512F loop)
// numpy's simd_exp_FLOAT (loops_exponent_log.dispatch.c.src), lane by lane: Cody-Waite reduction and a 5/2 rational
// polynomial with FMAs, scaled by 2^k through the exponent bits (AVX2 path's denormal handling).
static float np_expf(float x) {
    if (x != x) return x;
    if (x >= 88.72283935546875f) return INFINITY;
    if (x <= -103.97208404541015625f) return 0.0f;
    float q = x * 1.442695040888963407359924681001892137f;
    volatile float magic = 0x1.8p23f;  // (q + magic) - magic: round to nearest, in float32
    q = (q + magic) - magic;
    float r = std::fmaf(q, -6.93145752e-1f, x);
    r = std::fmaf(q, -1.42860677e-6f, r);
    r = std::fmaf(q, 0.0f, r);
    float num = std::fmaf(5.082762527590693718096e-04f, r, 6.757896990527504603057e-03f);
    num = std::fmaf(num, r, 5.114512081637298353406e-02f);
    num = std::fmaf(num, r, 2.473615434895520810817e-01f);
    num = std::fmaf(num, r, 7.257664613233124478488e-01f);
    num = std::fmaf(num, r, 9.999999999980870924916e-01f);
    float den = std::fmaf(2.159509375685829852307e-02f, r, -2.742335390411667452936e-01f);
    den = std::fmaf(den, r, 1.0f);
    float poly = num / den;
    uint32_t pb = f_bits(poly);
    if (q <= -125.0f) {
        float diff = -(q - -125.0f);
        int32_t two = (int32_t)(1u << (uint32_t)(int32_t)std::nearbyint(diff));
        float qq = q > -125.0f ? q : -125.0f;
        pb += (uint32_t)((int32_t)std::nearbyint(qq) << 23);
        return bits_f(pb) / (float)two;
    }
    pb += (uint32_t)((int32_t)std::nearbyint(q) << 23);
    return bits_f(pb);
}

// numpy float32 add.reduce (pairwise summation, 8 accumulators up to 128 elements) added to the initial 0
static float pw_sumf(const float* a, i64 n) {
    if (n < 8) {
        float r = -0.0f;
        for (i64 i = 0; i < n; i++) r += a[i];
        return r;
    }
    if (n <= 128) {
        float r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        i64 i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    i64 n2 = n / 2;
    n2 -= n2 % 8;
    return pw_sumf(a, n2) + pw_sumf(a + n2, n - n2);
}
static inline float np_sumf(const float* a, i64 n) { return 0.0f + pw_sumf(a, n); }

// ------------------------------------------------------------------ Python round(x, nd) for 0 <= nd <= 4
// Correctly rounded to nd decimals (ties to even on the exact binary value), as Python's float.__round__.
static double py_round(double x, int nd) {
    if (!(x == x) || x - x != 0 || x == 0) return x;
    static const double P10[5] = {1, 10, 100, 1000, 10000};
    static const uint64_t P5[5] = {1, 5, 25, 125, 625};
    bool neg = x < 0;
    double ax = neg ? -x : x;
    int e;
    double fr = std::frexp(ax, &e);                    // ax = fr * 2^e, 0.5 <= fr < 1
    uint64_t m = (uint64_t)std::ldexp(fr, 53);         // ax = m * 2^(e - 53)
    int s = e - 53 + nd;                               // ax * 10^nd = m * 5^nd * 2^s
    if (s >= 0) return x;                              // already a whole number of 10^-nd units
    if (ax >= 1e11) {                                  // (q below would pass 2^53; never met by scores)
        char b[64];
        std::snprintf(b, sizeof b, "%.*f", nd, x);
        return std::strtod(b, nullptr);
    }
    uint64_t t = m * P5[nd];                           // < 2^63
    int sh = -s;
    if (sh >= 64) return neg ? -0.0 : 0.0;             // below half a unit
    uint64_t q = t >> sh, r = t & ((uint64_t(1) << sh) - 1), half = uint64_t(1) << (sh - 1);
    if (r > half || (r == half && (q & 1))) q++;
    double v = (double)q / P10[nd];  // correctly rounded (q < 2^53, 10^nd exact): float(repr of the decimal)
    return neg ? -v : v;
}

// ------------------------------------------------------------------ MSVC STL std::sort (oneocr_onnx.msvc_sort)
// Introsort with MSVC's partition and insertion sort below 32 elements; the comparators used are not transitive, so
// the exact algorithm matters (std::sort of another library would order some pages differently).
template <class T, class LT>
struct MsvcSort {
    std::vector<T>& a;
    LT lt;
    void insertion(i64 first, i64 last) {
        for (i64 mid = first + 1; mid < last; mid++) {
            T val = a[mid];
            if (lt(val, a[first])) {
                for (i64 k = mid; k > first; k--) a[k] = a[k - 1];
                a[first] = val;
            } else {
                i64 hole = mid;
                while (lt(val, a[hole - 1])) {
                    a[hole] = a[hole - 1];
                    hole--;
                }
                a[hole] = val;
            }
        }
    }
    void med3(i64 f, i64 m, i64 l) {
        if (lt(a[m], a[f])) std::swap(a[m], a[f]);
        if (lt(a[l], a[m])) {
            std::swap(a[l], a[m]);
            if (lt(a[m], a[f])) std::swap(a[m], a[f]);
        }
    }
    void guess_median(i64 f, i64 m, i64 l) {
        if (l - f > 40) {
            i64 s = (l - f + 1) >> 3;
            med3(f, f + s, f + 2 * s);
            med3(m - s, m, m + s);
            med3(l - 2 * s, l - s, l);
            med3(f + s, m, l - s);
        } else {
            med3(f, m, l);
        }
    }
    std::pair<i64, i64> partition(i64 first, i64 last) {
        i64 mid = first + ((last - first) >> 1);
        guess_median(first, mid, last - 1);
        i64 pf = mid, pl = mid + 1;
        while (first < pf && !lt(a[pf - 1], a[pf]) && !lt(a[pf], a[pf - 1])) pf--;
        while (pl < last && !lt(a[pl], a[pf]) && !lt(a[pf], a[pl])) pl++;
        i64 gf = pl, gl = pf;
        for (;;) {
            for (; gf < last; gf++) {
                if (lt(a[pf], a[gf])) {
                } else if (lt(a[gf], a[pf])) {
                    break;
                } else if (pl != gf) {
                    std::swap(a[pl], a[gf]);
                    pl++;
                } else {
                    pl++;
                }
            }
            for (; first < gl; gl--) {
                if (lt(a[gl - 1], a[pf])) {
                } else if (lt(a[pf], a[gl - 1])) {
                    break;
                } else {
                    pf--;
                    if (pf != gl - 1) std::swap(a[pf], a[gl - 1]);
                }
            }
            if (gl == first && gf == last) return {pf, pl};
            if (gl == first) {
                if (pl != gf) std::swap(a[pf], a[pl]);
                pl++;
                std::swap(a[pf], a[gf]);
                pf++;
                gf++;
            } else if (gf == last) {
                gl--;
                pf--;
                if (gl != pf) std::swap(a[gl], a[pf]);
                pl--;
                std::swap(a[pf], a[pl]);
            } else {
                gl--;
                std::swap(a[gf], a[gl]);
                gf++;
            }
        }
    }
    void heap_sort(i64 first, i64 last) {  // (the Python reference sorts this rare case with sorted())
        std::stable_sort(a.begin() + first, a.begin() + last, lt);
    }
    void rec(i64 first, i64 last, i64 ideal) {
        for (;;) {
            if (last - first <= 32) {
                insertion(first, last);
                return;
            }
            if (ideal <= 0) {
                heap_sort(first, last);
                return;
            }
            std::pair<i64, i64> m = partition(first, last);
            ideal = (ideal >> 1) + (ideal >> 2);
            if (m.first - first < last - m.second) {
                rec(first, m.first, ideal);
                first = m.second;
            } else {
                rec(m.second, last, ideal);
                last = m.first;
            }
        }
    }
};

template <class T, class LT>
static void msvc_sort(std::vector<T>& a, LT lt) {
    MsvcSort<T, LT> s{a, lt};
    s.rec(0, (i64)a.size(), (i64)a.size());
}

// ------------------------------------------------------------------ resize helpers
// _resize_coeffs: source index and weights per output pixel of cv_resize_linear
static void resize_coeffs(int n_src, int n_dst, bool clamp, std::vector<i64>& sx, std::vector<float>& a0,
                          std::vector<float>& a1) {
    double scale = 1.0 / ((double)n_dst / (double)n_src);
    sx.resize(n_dst), a0.resize(n_dst), a1.resize(n_dst);
    for (int i = 0; i < n_dst; i++) {
        float fx = (float)(((double)i + 0.5) * scale - 0.5);
        i64 s = (i64)std::floor(fx);
        fx = fx - (float)s;
        if (clamp) {
            bool lo = s < 0, hi = s >= n_src - 1;
            if (lo || hi) fx = 0;
            s = lo ? 0 : (hi ? n_src - 1 : s);
        }
        sx[i] = s;
        a0[i] = 1.0f - fx;
        a1[i] = fx;
    }
}

// cv2.resize(float32 HxWx3, (dw, dh), INTER_AREA) for a shrink in both directions (OpenCV 4.x resizeArea_ /
// resizeAreaFast_, no HAL / IPP on x86 for this case), written channels first (3 x dh x dw). Returns false when
// OpenCV would not take the area path (a side grows).
static bool cv_resize_area_planar(const u8* rgb, int W, int H, int dw, int dh, float* out) {
    const int cn = 3;
    double inv_x = (double)dw / W, inv_y = (double)dh / H;
    double scale_x = 1. / inv_x, scale_y = 1. / inv_y;
    if (!(scale_x >= 1 && scale_y >= 1)) return false;
    int isx = cv_round(scale_x), isy = cv_round(scale_y);
    bool fast = std::fabs(scale_x - isx) < DBL_EPSILON && std::fabs(scale_y - isy) < DBL_EPSILON;
    i64 plane = (i64)dw * dh;
    auto S = [&](i64 y, i64 xc) { return (float)rgb[y * W * cn + xc]; };  // xc: x * cn + c
    if (fast) {
        int area = isx * isy;
        float scale = 1.f / (float)area;
        std::vector<int> ofs(area), xofs((size_t)dw * cn);
        // ofs[k] = sy * srcstep + sx * cn (srcstep in elements)
        for (int sy = 0, k = 0; sy < isy; sy++)
            for (int sx = 0; sx < isx; sx++) ofs[k++] = sy * W * cn + sx * cn;
        for (int dx = 0; dx < dw; dx++) {
            int j = dx * cn, sx = isx * j;
            for (int k = 0; k < cn; k++) xofs[j + k] = sx + k;
        }
        int dwidth1 = (W / isx) * cn, swidth = W * cn, dwidth = dw * cn;
        std::vector<float> D(dwidth);
        for (int dy = 0; dy < dh; dy++) {
            int sy0 = dy * isy;
            int w = sy0 + isy <= H ? dwidth1 : 0;
            if (sy0 >= H) {
                std::fill(D.begin(), D.end(), 0.f);
            } else {
                int dx = 0;
                const u8* base = rgb + (i64)sy0 * W * cn;
                for (; dx < w; dx++) {
                    const u8* Sp = base + xofs[dx];
                    float sum = 0;
                    int k = 0;
                    for (; k <= area - 4; k += 4)
                        sum += (((float)Sp[ofs[k]] + (float)Sp[ofs[k + 1]]) + (float)Sp[ofs[k + 2]]) +
                               (float)Sp[ofs[k + 3]];
                    for (; k < area; k++) sum += (float)Sp[ofs[k]];
                    D[dx] = sum * scale;
                }
                for (; dx < dwidth; dx++) {
                    float sum = 0;
                    int count = 0, sx0 = xofs[dx];
                    if (sx0 >= swidth) D[dx] = 0;
                    for (int sy = 0; sy < isy; sy++) {
                        if (sy0 + sy >= H) break;
                        for (int sx = 0; sx < isx * cn; sx += cn) {
                            if (sx0 + sx >= swidth) break;
                            sum += S(sy0 + sy, sx0 + sx);
                            count++;
                        }
                    }
                    D[dx] = (float)sum / count;
                }
            }
            for (int x = 0; x < dw; x++)
                for (int c = 0; c < cn; c++) out[c * plane + (i64)dy * dw + x] = D[x * cn + c];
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
    tab(W, dw, cn, scale_x, xt);
    tab(H, dh, 1, scale_y, yt);
    int dwidth = dw * cn;
    std::vector<float> buf(dwidth), sum(dwidth, 0.f);
    auto emit = [&](int dy) {
        for (int x = 0; x < dw; x++)
            for (int c = 0; c < cn; c++) out[c * plane + (i64)dy * dw + x] = sum[x * cn + c];
    };
    if (yt.empty()) return true;
    int prev_dy = yt[0].di;
    for (size_t j = 0; j < yt.size(); j++) {
        float beta = yt[j].alpha;
        int dy = yt[j].di, sy = yt[j].si;
        const u8* Sr = rgb + (i64)sy * W * cn;
        std::fill(buf.begin(), buf.end(), 0.f);
        for (const DA& d : xt) {
            int sxn = d.si, dxn = d.di;
            float alpha = d.alpha;
            float t0 = buf[dxn] + (float)Sr[sxn] * alpha;
            float t1 = buf[dxn + 1] + (float)Sr[sxn + 1] * alpha;
            float t2 = buf[dxn + 2] + (float)Sr[sxn + 2] * alpha;
            buf[dxn] = t0, buf[dxn + 1] = t1, buf[dxn + 2] = t2;
        }
        if (dy != prev_dy) {
            emit(prev_dy);
            for (int dx = 0; dx < dwidth; dx++) sum[dx] = beta * buf[dx];
            prev_dy = dy;
        } else {
            for (int dx = 0; dx < dwidth; dx++) sum[dx] += beta * buf[dx];
        }
    }
    emit(prev_dy);
    return true;
}
