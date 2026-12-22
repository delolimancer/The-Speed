// oneocr_native: C++ versions of the engine's hottest loops (oneocr_onnx.py), loaded through ctypes.
// Every function repeats the Python reference step for step in the same float32 / float64 arithmetic,
// so its output is bit-identical; the engine falls back to the Python code when this library is missing.
// Build with build_native.py (MSVC: /O2 /fp:precise, no /arch flag, so the compiler never fuses a*b+c;
// the explicit std::fma / std::fmaf calls are the DLL's own fused operations).
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

typedef int64_t i64;
typedef uint8_t u8;

#if defined(_M_X64) || defined(__x86_64__)
#include <emmintrin.h>
// cvRound(double): SSE2 conversion in the current rounding mode (nearest, ties to even)
static inline int cv_round(double v) { return _mm_cvtsd_si32(_mm_set_sd(v)); }
// np.clip(np.rint(v), 0, 255) as uint8 (clamping first gives the same integer)
static inline u8 rint_u8(float v) {
    float c = v > 0.0f ? (v < 255.0f ? v : 255.0f) : 0.0f;
    return (u8)_mm_cvtss_si32(_mm_set_ss(c));
}
#else
static inline int cv_round(double v) {
    double r = std::nearbyint(v);
    return (r >= -2147483648.0 && r < 2147483648.0) ? (int)r : INT32_MIN;
}
static inline u8 rint_u8(float v) {
    float c = v > 0.0f ? (v < 255.0f ? v : 255.0f) : 0.0f;
    return (u8)std::nearbyint(c);
}
#endif

API int on_version() { return 16; }

// ------------------------------------------------------------------ exact float helpers
// Tables come from Python (on_init) so both sides use the very same constants.
static float LOG_R[129], LOG_HI[129], LOG_LO[129];
static double EXP_T[64], EXP_INV, EXP_LN2;
static float RTAB[1024 * 4];  // OpenCV BilinearTab_f: [(fy * 32 + fx) * 4 + ky * 2 + kx]

API void on_init(const float* r, const float* hi, const float* lo, const double* et, double inv, double ln2) {
    std::memcpy(LOG_R, r, sizeof LOG_R);
    std::memcpy(LOG_HI, hi, sizeof LOG_HI);
    std::memcpy(LOG_LO, lo, sizeof LOG_LO);
    std::memcpy(EXP_T, et, sizeof EXP_T);
    EXP_INV = inv;
    EXP_LN2 = ln2;
    float t1[64];
    const float scale = 1.f / 32;
    for (int i = 0; i < 32; i++) {
        float x = i * scale;
        t1[2 * i] = 1.f - x;
        t1[2 * i + 1] = x;
    }
    for (int i = 0; i < 32; i++)
        for (int j = 0; j < 32; j++)
            for (int k1 = 0; k1 < 2; k1++)
                for (int k2 = 0; k2 < 2; k2++)
                    RTAB[(i * 32 + j) * 4 + k1 * 2 + k2] = t1[i * 2 + k1] * t1[j * 2 + k2];
}

static inline float bits_f(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

static inline uint32_t f_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}

// dll_expf: the DLL's double-precision expf (its fused steps; equal to the Python reference, which only
// takes the fused path near float32 ties because elsewhere both round the same).
static inline float dll_expf(float x) {
    double d = x;
    double n = std::nearbyint(d * EXP_INV);
    if (!(std::fabs(n) < 1e9))  // the result is 0 or inf long before this
        return d > 0 ? INFINITY : 0.f;
    i64 ni = (i64)n;
    double T = EXP_T[ni & 63];
    double r = std::fma(-n, EXP_LN2, d);
    double y = std::fma(std::fma(r * r, std::fma(1.0 / 6, r, 0.5), r), T, T);
    return (float)std::ldexp(y, (int)((ni - (ni & 63)) >> 6));
}

static const float C_0125 = (float)0.0125, C_112 = (float)(1.0 / 12), C_13 = (float)(1.0 / 3);
static const float C_FAR = (float)-23.025850296020508, C_M5E9 = (float)-5e9, C_M1E10 = (float)-1e10;

static inline float dll_logf(float x) {
    uint32_t bits = f_bits(x);
    float xe = (float)((int)(bits >> 23) - 127);
    uint32_t m = bits & 0x7FFFFF;
    float g = x - 1.f;
    if (std::fabs(g) < 0.0625f) {
        float u = g / (2.f + g);
        float u2 = u + u;
        float v = u2 * u2;
        float p = std::fmaf(std::fmaf(v, C_0125, C_112), u2 * v, -(g * u));
        return g + p;
    }
    uint32_t j = (m >> 16) + ((m >> 15) & 1);
    float u = (bits_f((j << 16) | 0x3F000000) - bits_f(m | 0x3F000000)) * LOG_R[j];
    float poly = std::fmaf(std::fmaf(C_13, u, 0.5f), u * u, u);
    float t3 = std::fmaf(LOG_LO[128], xe, -poly) + LOG_LO[j];
    return std::fmaf(LOG_HI[128], xe, LOG_HI[j]) + t3;
}

static inline float dll_logaddexp(float a, float b) {
    float mx, mn;
    if (b > a) {
        mx = b;
        mn = a;
    } else {
        mx = a;
        mn = b;
    }
    float d = mn - mx;
    if (C_FAR > d)
        return C_M5E9 > mx ? C_M1E10 : mx;
    return dll_logf(dll_expf(d) + 1.f) + mx;
}

API void on_expf(const float* x, float* out, i64 n) {
    for (i64 i = 0; i < n; i++) out[i] = dll_expf(x[i]);
}

API void on_logf(const float* x, float* out, i64 n) {
    for (i64 i = 0; i < n; i++) out[i] = dll_logf(x[i]);
}

API void on_logaddexp(const float* a, const float* b, float* out, i64 n) {
    for (i64 i = 0; i < n; i++) out[i] = dll_logaddexp(a[i], b[i]);
}

// ------------------------------------------------------------------ recognizer lattice (0x50a4a0)
// OneOCR._build_lattice: per frame the classes above log(raw), folded to case groups (sorted by group, then
// class) and merged left to right with logaddexp; blank-run frames keep only the blank. Outputs the frames
// flattened (starts[T + 1], keys, vals, dll_expf(vals)) and the beam lattice (astarts[T + 1], akeys, avals).
// Returns the number of entries needed: if it exceeds cap nothing past cap was written; call again.
// `bkey`: the key of the blank class (its column is `blank`; the two differ when lp holds a line's own classes only).
static i64 lattice(const float* lp, int T, int C, const i64* fold, float RAW, float BTH, float ARC, int blank, i64 bkey,
                   i64 cap, i64* starts, i64* keys, float* vals, float* ev, i64* astarts, i64* akeys,
                   float* avals) {
    std::vector<std::pair<i64, int>> tmp;
    i64 n = 0, na = 0;
    int run = -1, prevc = blank;
    starts[0] = astarts[0] = 0;
    for (int t = 0; t < T; t++) {
        const float* row = lp + (i64)t * C;
        float bv = row[blank];
        bool full = true, barc = false;
        if (bv > BTH) {
            bool f = false;
            if (run < 0) {
                if (prevc != blank && row[prevc] > RAW)
                    f = true;
                else
                    run = t;
            }
            barc = f || run == t;
            full = f;
        } else {
            run = -1;
        }
        if (!full) {
            if (n < cap) {
                keys[n] = bkey;
                vals[n] = bv;
                ev[n] = dll_expf(bv);
            }
            n++;
            if (barc) {
                if (na < cap) {
                    akeys[na] = bkey;
                    avals[na] = 0.f;
                }
                na++;
            }
            starts[t + 1] = n;
            astarts[t + 1] = na;
            continue;
        }
        tmp.clear();
        int bestc = -1;
        float bestv = 0.f;
        for (int c = 0; c < C; c++) {
            float v = row[c];
            if (v > RAW) {
                tmp.emplace_back(fold[c], c);
                if (bestc < 0 || v > bestv) {
                    bestc = c;
                    bestv = v;
                }
            }
        }
        if (bestc >= 0)
            prevc = bestc;
        std::sort(tmp.begin(), tmp.end());
        if (barc) {
            if (na < cap) {
                akeys[na] = bkey;
                avals[na] = 0.f;
            }
            na++;
        }
        size_t i = 0;
        while (i < tmp.size()) {
            i64 k = tmp[i].first;
            float m = row[tmp[i].second];
            size_t j = i + 1;
            for (; j < tmp.size() && tmp[j].first == k; j++) m = dll_logaddexp(m, row[tmp[j].second]);
            if (n < cap) {
                keys[n] = k;
                vals[n] = m;
                ev[n] = dll_expf(m);
            }
            n++;
            if (!barc && m > ARC) {
                if (na < cap) {
                    akeys[na] = k;
                    avals[na] = m;
                }
                na++;
            }
            i = j;
        }
        starts[t + 1] = n;
        astarts[t + 1] = na;
    }
    return std::max(n, na);
}
API i64 on_lattice(const float* lp, int T, int C, const i64* fold, float RAW, float BTH, float ARC, int blank,
                   i64 cap, i64* starts, i64* keys, float* vals, float* ev, i64* astarts, i64* akeys,
                   float* avals) {
    return lattice(lp, T, C, fold, RAW, BTH, ARC, blank, blank, cap, starts, keys, vals, ev, astarts, akeys, avals);
}

// ------------------------------------------------------------------ n-best beam search (0x4fa610)
struct BNode {
    i64 k;
    float s;
    int parent;  // index into the pool of surviving beams, -1 for none
};

static void heap_hole_up(std::vector<BNode>& h, int hole, int top, const BNode& val) {
    int idx = (hole - 1) >> 1;
    while (top < hole && h[idx].s > val.s) {
        h[hole] = h[idx];
        hole = idx;
        idx = (hole - 1) >> 1;
    }
    h[hole] = val;
}

static void heap_hole_down(std::vector<BNode>& h, int hole, int bottom, BNode val) {
    int top = hole, idx = hole;
    int max_nl = (bottom - 1) >> 1;
    while (idx < max_nl) {
        idx = 2 * idx + 2;
        if (h[idx].s > h[idx - 1].s) idx -= 1;
        h[hole] = h[idx];
        hole = idx;
    }
    if (idx == max_nl && bottom % 2 == 0) {
        h[hole] = h[bottom - 1];
        hole = bottom - 1;
    }
    heap_hole_up(h, hole, top, val);
}

static void make_heap_(std::vector<BNode>& h) {
    int n = (int)h.size();
    for (int hole = n / 2 - 1; hole >= 0; hole--) heap_hole_down(h, hole, n, h[hole]);
}

static void sort_heap_(std::vector<BNode>& h) {
    for (int last = (int)h.size(); last > 1; last--) {
        BNode val = h[last - 1];
        h[last - 1] = h[0];
        heap_hole_down(h, 0, last - 1, val);
    }
}

static void sort_desc(std::vector<BNode>& v) {
    std::stable_sort(v.begin(), v.end(), [](const BNode& a, const BNode& b) { return a.s > b.s; });
}

// dll_nbest over frames s..e of the flattened beam lattice. Results (best first) go to out (bytes, the i-th
// string is out[off[i]:off[i + 1]]) and scores. Returns the count, or -(bytes needed) if outcap is too small.
API i64 on_nbest(const i64* astarts, const i64* akeys, const float* avals, int s, int e, i64 blank, i64 space,
                 const u8* tokbuf, const i64* tokoff, i64 ntok, int beam, u8* out, i64 outcap, i64* off,
                 float* scores) {
    const float NEG = -FLT_MAX;
    auto empty = [&](int t) { return astarts[t] == astarts[t + 1]; };
    while (empty(s) && s < e) s++;
    while (empty(e) && s < e) e--;
    if (s > e) return 0;
    std::vector<BNode> pool, cur, h;
    for (i64 a = astarts[s]; a < astarts[s + 1]; a++)
        if (avals[a] != NEG) cur.push_back({akeys[a], avals[a], -1});
    if ((int)cur.size() > beam) {
        h.assign(cur.begin(), cur.begin() + beam);
        make_heap_(h);
        for (size_t i = beam; i < cur.size(); i++)
            if (cur[i].s > h[0].s) heap_hole_down(h, 0, beam, cur[i]);
        sort_heap_(h);
        cur.swap(h);
    } else {
        sort_desc(cur);
    }
    std::vector<int> cid;  // pool index of each beam in cur
    auto pin = [&]() {
        cid.resize(cur.size());
        for (size_t i = 0; i < cur.size(); i++) {
            cid[i] = (int)pool.size();
            pool.push_back(cur[i]);
        }
    };
    pin();
    for (int t = s + 1; t <= e; t++) {
        if (empty(t)) continue;
        h.clear();
        for (i64 a = astarts[t]; a < astarts[t + 1]; a++) {
            float x = avals[a];
            if (x == NEG) continue;
            for (size_t pi = 0; pi < cur.size(); pi++) {
                BNode nd{akeys[a], cur[pi].s + x, cid[pi]};
                if ((int)h.size() < beam) {
                    h.push_back(nd);
                    if ((int)h.size() == beam) make_heap_(h);
                } else if (h[0].s > nd.s) {
                    break;
                } else {
                    BNode last = h[beam - 1];
                    h[beam - 1] = h[0];
                    heap_hole_down(h, 0, beam - 1, last);
                    h[beam - 1] = nd;
                    heap_hole_up(h, beam - 1, 0, nd);
                }
            }
        }
        cur = h;
        sort_desc(cur);
        pin();
    }
    std::vector<std::pair<std::string, float>> merged;
    std::vector<i64> ids;
    for (size_t ci = 0; ci < cur.size(); ci++) {
        ids.clear();
        int p = cid[ci];
        while (p >= 0) {
            const BNode& nd = pool[p];
            if (nd.k != blank && (nd.parent < 0 || nd.k != pool[nd.parent].k)) ids.push_back(nd.k);
            p = nd.parent;
        }
        std::reverse(ids.begin(), ids.end());
        size_t a = 0, b = ids.size();
        while (a < b && ids[a] == space) a++;
        while (b > a && ids[b - 1] == space) b--;
        if (a == b) continue;
        std::string key;
        for (size_t i = a; i < b; i++) {
            if (ids[i] == space)
                key += ' ';
            else if (ids[i] >= 0 && ids[i] < ntok)
                key.append((const char*)tokbuf + tokoff[ids[i]], (size_t)(tokoff[ids[i] + 1] - tokoff[ids[i]]));
            else
                return -1;  // unknown id: let Python handle it
        }
        float sc = cur[ci].s;
        bool found = false;
        for (auto& kv : merged)
            if (kv.first == key) {
                kv.second = dll_logaddexp(kv.second, sc);
                found = true;
                break;
            }
        if (!found) merged.emplace_back(std::move(key), sc);
    }
    std::stable_sort(merged.begin(), merged.end(),
                     [](const std::pair<std::string, float>& x, const std::pair<std::string, float>& y) {
                         return x.second > y.second;
                     });
    i64 need = 0;
    for (auto& kv : merged) need += (i64)kv.first.size();
    if (need > outcap) return -need - 1;
    i64 o = 0;
    off[0] = 0;
    for (size_t i = 0; i < merged.size(); i++) {
        std::memcpy(out + o, merged[i].first.data(), merged[i].first.size());
        o += (i64)merged[i].first.size();
        off[i + 1] = o;
        scores[i] = merged[i].second;
    }
    return (i64)merged.size();
}

// ------------------------------------------------------------------ rectify (BaseNormalizer)
static inline int reflect101(int p, int len) {
    if ((unsigned)p < (unsigned)len) return p;
    if (len == 1) return 0;
    do {
        if (p < 0)
            p = -p - 1 + 1;
        else
            p = len - 1 - (p - len) - 1;
    } while ((unsigned)p >= (unsigned)len);
    return p;
}

// rectify_polygon's triangle warps: for triangle k, rect[8k..] = (sx, sy, sw, sh, x0, dy, dw, dh), M[6k..] its
// 2x3 affine (patch -> destination), masks its dh x dw fillConvexPoly mask (concatenated). Each masked pixel of
// out[dy:dy+dh, x0:x0+dw] gets warpAffine (OpenCV 4.10 fixed-point coordinates, bilinear, BORDER_REFLECT_101
// inside the patch img[sy:sy+sh, sx:sx+sw]) of the patch. img: rows x cols x C, uint8 or float32.
template <typename T, int CC>
static void warp_rows(const T* src, int cols, int Cdyn, float* out, int W, int sx, int sy, int sw, int sh, int x0,
                      int dy, int dw, int dh, double a12, double b1, double a22, double b2, const i64* ad,
                      const i64* bd, const u8* mk) {
    const int C = CC ? CC : Cdyn;
    const double scale = 1024.0;
    for (int y = 0; y < dh; y++) {
        i64 X0 = (i64)cv_round((a12 * (double)y + b1) * scale) + 16;
        i64 Y0 = (i64)cv_round((a22 * (double)y + b2) * scale) + 16;
        float* orow = out + ((i64)(dy + y) * W + x0) * C;
        const u8* mrow = mk + (i64)y * dw;
        for (int x = 0; x < dw; x++) {
            if (!mrow[x]) continue;
            i64 X = (X0 + ad[x]) >> 5, Y = (Y0 + bd[x]) >> 5;
            i64 ix = std::min<i64>(std::max<i64>(X >> 5, -32768), 32767);
            i64 iy = std::min<i64>(std::max<i64>(Y >> 5, -32768), 32767);
            const float* w = RTAB + ((Y & 31) * 32 + (X & 31)) * 4;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
            int xa, xb, ya, yb;
            if ((unsigned)ix < (unsigned)(sw - 1) && (unsigned)iy < (unsigned)(sh - 1)) {
                xa = (int)ix;
                xb = xa + 1;
                ya = (int)iy;
                yb = ya + 1;
            } else {
                xa = reflect101((int)ix, sw);
                xb = reflect101((int)ix + 1, sw);
                ya = reflect101((int)iy, sh);
                yb = reflect101((int)iy + 1, sh);
            }
            const T* r0 = src + ((i64)(sy + ya) * cols + sx) * C;
            const T* r1 = src + ((i64)(sy + yb) * cols + sx) * C;
            const T *s0 = r0 + (i64)xa * C, *s1 = r0 + (i64)xb * C, *s2 = r1 + (i64)xa * C, *s3 = r1 + (i64)xb * C;
            float* o = orow + (i64)x * C;
            for (int c = 0; c < C; c++)
                o[c] = (float)s0[c] * w0 + (float)s1[c] * w1 + (float)s2[c] * w2 + (float)s3[c] * w3;
        }
    }
}

// One triangle of rectify_polygon: rect (sx, sy, sw, sh, x0, dy, dw, dh), M its 2x3 affine (patch -> destination),
// mask its dh x dw fillConvexPoly mask. Each masked pixel of out[dy:dy+dh, x0:x0+dw] gets warpAffine (OpenCV 4.10
// fixed-point coordinates, bilinear, BORDER_REFLECT_101 inside the patch img[sy:sy+sh, sx:sx+sw]) of the patch.
static void warp_tri(const void* img, int is_u8, int cols, int C, float* out, int W, const int* r, const double* M,
                     const u8* mk, std::vector<i64>& ad, std::vector<i64>& bd) {
    int sx = r[0], sy = r[1], sw = r[2], sh = r[3], x0 = r[4], dy = r[5], dw = r[6], dh = r[7];
    double D = M[0] * M[4] - M[1] * M[3];
    D = D != 0 ? 1.0 / D : 0.0;
    double a11 = M[4] * D, a22 = M[0] * D, a12 = -M[1] * D, a21 = -M[3] * D;
    double b1 = -a11 * M[2] - a12 * M[5];
    double b2 = -a21 * M[2] - a22 * M[5];
    const double scale = 1024.0;
    ad.resize(dw);
    bd.resize(dw);
    for (int x = 0; x < dw; x++) {
        ad[x] = cv_round(a11 * (double)x * scale);
        bd[x] = cv_round(a21 * (double)x * scale);
    }
    if (is_u8 && C == 3)
        warp_rows<u8, 3>((const u8*)img, cols, C, out, W, sx, sy, sw, sh, x0, dy, dw, dh, a12, b1, a22, b2, ad.data(),
                         bd.data(), mk);
    else if (is_u8)
        warp_rows<u8, 0>((const u8*)img, cols, C, out, W, sx, sy, sw, sh, x0, dy, dw, dh, a12, b1, a22, b2, ad.data(),
                         bd.data(), mk);
    else if (C == 3)
        warp_rows<float, 3>((const float*)img, cols, C, out, W, sx, sy, sw, sh, x0, dy, dw, dh, a12, b1, a22, b2,
                            ad.data(), bd.data(), mk);
    else
        warp_rows<float, 0>((const float*)img, cols, C, out, W, sx, sy, sw, sh, x0, dy, dw, dh, a12, b1, a22, b2,
                            ad.data(), bd.data(), mk);
}

// rectify_polygon's triangle warps with Python-built rects, affines and masks (masks concatenated).
API int on_rectify(const void* img, int is_u8, int rows, int cols, int C, float* out, int H, int W, int ntri,
                   const int32_t* rect, const double* Ms, const u8* masks) {
    std::vector<i64> ad, bd;
    i64 mo = 0;
    for (int k = 0; k < ntri; k++) {
        const int32_t* r = rect + 8 * k;
        int sx = r[0], sy = r[1], sw = r[2], sh = r[3], x0 = r[4], dy = r[5], dw = r[6], dh = r[7];
        if (sx < 0 || sy < 0 || sw <= 0 || sh <= 0 || sx + sw > cols || sy + sh > rows || x0 < 0 || dy < 0 ||
            x0 + dw > W || dy + dh > H || dw <= 0 || dh <= 0)
            return -1;
        warp_tri(img, is_u8, cols, C, out, W, r, Ms + 6 * k, masks + mo, ad, bd);
        mo += (i64)dw * dh;
    }
    return 0;
}

static bool cv_affine3(const float src[3][2], const float dst[3][2], double M[6]);
static bool cv_fill_convex(u8* img, int w, int h, const int* vx, const int* vy, int npts);

static inline float hypf_np(float ax, float ay, float bx, float by) {
    float dx = bx - ax, dy = by - ay;
    float s = dx * dx + dy * dy;
    return std::sqrt(s);
}

// rectify_polygon's piece plan: widths of the unrolled pieces. Returns W, or -1 if anything is not finite / huge
// (the Python path then handles it). a, b, off: per piece (n - 1 entries).
static int rect_plan(const float* top, const float* bot, int n, int height, float* a, float* b, int* off) {
    if (n < 2 || height <= 0) return -1;
    float s = 0.0f;
    for (int i = 0; i < n; i++) s = s + hypf_np(top[2 * i], top[2 * i + 1], bot[2 * i], bot[2 * i + 1]);
    float scale = (float)height / (s / (float)n);
    float cum = 0.0f;
    for (int k = 0; k + 1 < n; k++) {
        float wk = hypf_np(top[2 * k], top[2 * k + 1], top[2 * k + 2], top[2 * k + 3]) * scale;
        float fl = std::floor(cum);
        float nxt = cum + wk;
        if (!std::isfinite(nxt) || !(std::fabs(nxt) < 1e7f)) return -1;
        a[k] = cum - fl;
        b[k] = nxt - fl;
        off[k] = (int)fl;
        cum = nxt;
    }
    float wf = cum + 1.0f;
    if (!(wf >= 1.0f && wf < 1e7f)) return -1;
    return (int)wf;
}

API int on_rect_width(const float* top, const float* bot, int n, int height) {
    if (n > 64) return -1;
    float a[64], b[64];
    int off[64];
    return rect_plan(top, bot, n, height, a, b, off);
}

// Whole rectify_polygon (BaseNormalizer) on one line: piece plan, both triangles of every piece (bounding rects,
// getAffineTransform, fillConvexPoly mask, masked warp), then np.clip(np.rint(crop), 0, 255) as uint8 into
// out8 (height x W x C). Mapper data per kept triangle (PieceMapper.add): mtris 6 floats (destination + off),
// minv 10 floats. Returns the number of kept triangles, or -1 to fall back to the Python path.
API int on_rectify_poly(const void* img, int is_u8, int rows, int cols, int C, const float* top, const float* bot,
                        int n, int height, int W, float mx0, float my0, u8* out8, float* mtris, float* minv) {
    if (n > 64 || n < 2) return -1;
    float pa[64], pb[64];
    int poff[64];
    if (rect_plan(top, bot, n, height, pa, pb, poff) != W) return -1;
    for (int i = 0; i < 2 * n; i++)
        if (!(std::fabs(top[i]) < 1e9f) || !(std::fabs(bot[i]) < 1e9f)) return -1;
    std::vector<float> out((size_t)height * W * C, 0.0f);
    std::vector<u8> mask;
    std::vector<i64> ad, bd;
    float yb = (float)(height - 1);
    int nk = 0;
    for (int k = 0; k + 1 < n; k++) {
        float a = pa[k], b = pb[k];
        int off = poff[k];
        float tri[2][3][2] = {{{top[2 * k], top[2 * k + 1]}, {top[2 * k + 2], top[2 * k + 3]}, {bot[2 * k], bot[2 * k + 1]}},
                              {{bot[2 * k], bot[2 * k + 1]}, {bot[2 * k + 2], bot[2 * k + 3]}, {top[2 * k + 2], top[2 * k + 3]}}};
        float dtri[2][3][2] = {{{a, 0.0f}, {b, 0.0f}, {a, yb}}, {{a, yb}, {b, yb}, {b, 0.0f}}};
        for (int t = 0; t < 2; t++) {
            int lo[2], hi[2], dlo[2], dhi[2];
            for (int c = 0; c < 2; c++) {
                float mn = std::min(std::min(tri[t][0][c], tri[t][1][c]), tri[t][2][c]);
                float mxv = std::max(std::max(tri[t][0][c], tri[t][1][c]), tri[t][2][c]);
                lo[c] = (int)std::floor(mn);
                hi[c] = (int)std::floor(mxv);
                mn = std::min(std::min(dtri[t][0][c], dtri[t][1][c]), dtri[t][2][c]);
                mxv = std::max(std::max(dtri[t][0][c], dtri[t][1][c]), dtri[t][2][c]);
                dlo[c] = (int)std::floor(mn);
                dhi[c] = (int)std::floor(mxv);
            }
            int sx = lo[0], sy = lo[1], dx = dlo[0], dy = dlo[1];
            int sw = std::min(cols - sx, hi[0] - sx + 2), sh = std::min(rows - sy, hi[1] - sy + 2);
            int dw = std::min(W - off - dx, dhi[0] - dx + 2), dh = std::min(height - dy, dhi[1] - dy + 2);
            if (sx < 0 || sy < 0 || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) continue;
            float s3[3][2], d3[3][2];
            for (int i = 0; i < 3; i++) {
                s3[i][0] = tri[t][i][0] - (float)sx;
                s3[i][1] = tri[t][i][1] - (float)sy;
                d3[i][0] = dtri[t][i][0] - (float)dx;
                d3[i][1] = dtri[t][i][1] - (float)dy;
            }
            double M[6];
            if (!cv_affine3(s3, d3, M)) return -1;
            double D = M[0] * M[4] - M[1] * M[3];
            D = D != 0 ? 1.0 / D : 0.0;
            float* mt = mtris + 6 * nk;
            float* mi = minv + 10 * nk;
            for (int i = 0; i < 3; i++) {
                mt[2 * i] = dtri[t][i][0] + (float)off;
                mt[2 * i + 1] = dtri[t][i][1] + 0.0f;
            }
            mi[0] = (float)(M[4] * D);
            mi[1] = (float)(-M[1] * D);
            mi[2] = (float)(-M[3] * D);
            mi[3] = (float)(M[0] * D);
            mi[4] = (float)M[2];
            mi[5] = (float)M[5];
            mi[6] = (float)((double)sx - (double)mx0);
            mi[7] = (float)((double)sy - (double)my0);
            mi[8] = (float)(off + dx);
            mi[9] = (float)dy;
            nk++;
            mask.assign((size_t)dw * dh, 0);
            int vx[3], vy[3];
            for (int i = 0; i < 3; i++) {
                vx[i] = (int)dtri[t][i][0] - dx;
                vy[i] = (int)dtri[t][i][1] - dy;
            }
            if (!cv_fill_convex(mask.data(), dw, dh, vx, vy, 3)) return -1;
            int r[8] = {sx, sy, sw, sh, off + dx, dy, dw, dh};
            warp_tri(img, is_u8, cols, C, out.data(), W, r, M, mask.data(), ad, bd);
        }
    }
    size_t m = out.size();
    for (size_t i = 0; i < m; i++) out8[i] = rint_u8(out[i]);
    return nk;
}

// ------------------------------------------------------------------ resize (cv_resize_linear)
// Horizontal pass a0*S0 + a1*S1 into float rows, then vertical b0*H0 + b1*H1 (float32, no FMA).
// xo/x1: source columns, yo/y1: source rows (already clipped), per output pixel.
// One horizontally interpolated row: d[x] = S[xo[x]] * a0[x] + S[x1[x]] * a1[x] per channel.
template <typename T, int CC>
static void resize_hrow(const T* row, int dw, int Cdyn, const i64* xo, const i64* x1, const float* xa0,
                        const float* xa1, float* d) {
    const int C = CC ? CC : Cdyn;
    for (int x = 0; x < dw; x++) {
        const T* pa = row + xo[x] * C;
        const T* pb = row + x1[x] * C;
        float a0 = xa0[x], a1 = xa1[x];
        float* o = d + (i64)x * C;
        for (int c = 0; c < C; c++) o[c] = (float)pa[c] * a0 + (float)pb[c] * a1;
    }
}

// Output rows [y_begin, y_end) of on_resize; planar: out is C x dh x dw (channels first) instead of dh x dw x C.
static int resize_rows(const void* src, int is_u8, int H, int W, int C, float* out, int dh, int dw, const i64* xo,
                       const i64* x1, const float* xa0, const float* xa1, const i64* yo, const i64* y1,
                       const float* yb0, const float* yb1, int y_begin, int y_end, bool planar) {
    const u8* s8 = (const u8*)src;
    const float* sf = (const float*)src;
    i64 rw = (i64)dw * C;
    std::vector<float> r0(rw), r1(rw);
    i64 c0 = -1, c1 = -1;  // source rows held by r0, r1
    auto hrow = [&](i64 y, float* d) {
        if (is_u8 && C == 3)
            resize_hrow<u8, 3>(s8 + y * W * 3, dw, 3, xo, x1, xa0, xa1, d);
        else if (is_u8)
            resize_hrow<u8, 0>(s8 + y * W * C, dw, C, xo, x1, xa0, xa1, d);
        else if (C == 3)
            resize_hrow<float, 3>(sf + y * W * 3, dw, 3, xo, x1, xa0, xa1, d);
        else
            resize_hrow<float, 0>(sf + y * W * C, dw, C, xo, x1, xa0, xa1, d);
    };
    for (int y = y_begin; y < y_end; y++) {
        i64 ya = yo[y], yb = y1[y];
        if (ya < 0 || ya >= H || yb < 0 || yb >= H) return -1;
        if (ya == c1 && c1 >= 0) {
            std::swap(r0, r1);
            std::swap(c0, c1);
        }
        if (ya != c0) {
            hrow(ya, r0.data());
            c0 = ya;
        }
        if (yb != c1) {
            if (yb == c0)
                std::copy(r0.begin(), r0.end(), r1.begin());
            else
                hrow(yb, r1.data());
            c1 = yb;
        }
        float b0 = yb0[y], b1 = yb1[y];
        if (!planar) {
            float* o = out + (i64)y * rw;
            for (i64 i = 0; i < rw; i++) o[i] = r0[i] * b0 + r1[i] * b1;
        } else {
            for (int c = 0; c < C; c++) {
                float* o = out + ((i64)c * dh + y) * dw;
                const float* p0 = r0.data() + c;
                const float* p1 = r1.data() + c;
                for (int x = 0; x < dw; x++) o[x] = p0[(i64)x * C] * b0 + p1[(i64)x * C] * b1;
            }
        }
    }
    return 0;
}

API int on_resize(const void* src, int is_u8, int H, int W, int C, float* out, int dh, int dw, const i64* xo,
                  const i64* x1, const float* xa0, const float* xa1, const i64* yo, const i64* y1, const float* yb0,
                  const float* yb1) {
    return resize_rows(src, is_u8, H, W, C, out, dh, dw, xo, x1, xa0, xa1, yo, y1, yb0, yb1, 0, dh, false);
}

// Exact 2x shrink: ((s00 + s01) + s10 + s11) * 0.25.
API void on_half(const void* src, int is_u8, int H, int W, int C, float* out) {
    const u8* s8 = (const u8*)src;
    const float* sf = (const float*)src;
    int dh = H / 2, dw = W / 2;
    for (int y = 0; y < dh; y++)
        for (int x = 0; x < dw; x++)
            for (int c = 0; c < C; c++) {
                i64 a = ((i64)(2 * y) * W + 2 * x) * C + c, b = a + (i64)W * C;
                float v00 = is_u8 ? s8[a] : sf[a], v01 = is_u8 ? s8[a + C] : sf[a + C];
                float v10 = is_u8 ? s8[b] : sf[b], v11 = is_u8 ? s8[b + C] : sf[b + C];
                out[((i64)y * dw + x) * C + c] = (((v00 + v01) + v10) + v11) * 0.25f;
            }
}

// ------------------------------------------------------------------ SegLink segments of one component
// segment_nodes + seg_chain_pairs + seg_affinities + seg_chains (0x5b0500 / 0x5b34a0 / 0x5b2330 / 0x5b2670 /
// 0x5b3780 / 0x649030), float32 like the DLL.
static const float F_EPS8 = (float)1e-8, F_015 = (float)0.15, F_001 = (float)0.01;

static inline float np_max(float a, float b) { return (a >= b || a != a) ? a : b; }
static inline float np_min(float a, float b) { return (a <= b || a != a) ? a : b; }

static float poly_area_f(const float* X, const float* Y, int n) {
    if (n < 3) return 0.f;
    float s = 0.f;
    for (int i = 1; i < n - 1; i++) s = s + X[i] * (Y[i + 1] - Y[i - 1]);
    s = (X[0] * (Y[1] - Y[n - 1]) + s) + X[n - 1] * (Y[0] - Y[n - 2]);
    return s * 0.5f;
}

// _tri_clip_area: |area| of triangle B clipped by the half-planes of triangle A.
static float tri_clip_area(const float A[3][2], const float B[3][2]) {
    float px[32], py[32], ox[32], oy[32];
    int n = 3;
    for (int i = 0; i < 3; i++) {
        px[i] = B[i][0];
        py[i] = B[i][1];
    }
    for (int k = 0; k < 3; k++) {
        if (n == 0) break;
        float ax0 = A[k][0], ay0 = A[k][1], ax1 = A[(k + 1) % 3][0], ay1 = A[(k + 1) % 3][1];
        float dx = ax1 - ax0, dy = ay1 - ay0;
        double tol = (double)(dx * dx + dy * dy) * 1e-6;
        auto side = [&](float x, float y) -> int {
            float c = (y - ay0) * dx - (x - ax0) * dy;
            if (tol > (double)(c * c)) return 0;
            return c > 0.f ? 1 : -1;
        };
        int m = 0;
        int s0 = side(px[0], py[0]);
        for (int i = 0; i < n; i++) {
            float pxx = px[i], pyy = py[i];
            int q = (i + 1) % n;
            float qx = px[q], qy = py[q];
            if (s0 >= 0) {
                ox[m] = pxx;
                oy[m] = pyy;
                m++;
            }
            int s1 = side(qx, qy);
            if (s0 * s1 < 0) {
                float ex = qx - pxx, ey = ay0 - ay1, fy = pyy - qy;
                float den = ex * ey - fy * dx;
                float ca = ay1 * ax0 - ay0 * ax1;
                float cs = qy * pxx - qx * pyy;
                ox[m] = (cs * dx - ca * ex) / den;
                oy[m] = (ca * fy - cs * ey) / den;
                m++;
            }
            s0 = s1;
        }
        for (int i = 0; i < m; i++) {
            px[i] = ox[i];
            py[i] = oy[i];
        }
        n = m;
    }
    return std::fabs(poly_area_f(px, py, n));
}

static bool tri_orient(float t[3][2]) {
    float x0 = t[0][0], y0 = t[0][1], x1 = t[1][0], y1 = t[1][1], x2 = t[2][0], y2 = t[2][1];
    float c = (y2 - y1) * (x1 - x0) - (y1 - y0) * (x2 - x1);
    if (std::fabs(c) < F_EPS8 || c > 0.f) return true;
    std::swap(t[1][0], t[2][0]);
    std::swap(t[1][1], t[2][1]);
    return false;
}

struct SNode {
    float c[4][2];
    float x0, y0, x1, y1, cx, cy, slope, area;
};

static float seg_affinity(const SNode& a, const SNode& b) {
    if (a.x0 >= b.x1 || a.y0 >= b.y1 || b.x0 >= a.x1 || b.y0 >= a.y1) return 0.f;
    static const int TI[2][3] = {{0, 1, 2}, {0, 2, 3}};
    float A[2][3][2], B[2][3][2];
    for (int i = 0; i < 2; i++)
        for (int v = 0; v < 3; v++)
            for (int d = 0; d < 2; d++) {
                A[i][v][d] = a.c[TI[i][v]][d];
                B[i][v][d] = b.c[TI[i][v]][d];
            }
    bool fa0 = tri_orient(A[0]), fb0 = tri_orient(B[0]), fa1 = tri_orient(A[1]), fb1 = tri_orient(B[1]);
    bool fa[2] = {fa0, fa1}, fb[2] = {fb0, fb1};
    float inter = 0.f;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            float v = tri_clip_area(A[i], B[j]);
            inter = fa[i] == fb[j] ? inter + v : inter - v;
        }
    if (std::fabs(inter) < F_EPS8) return 0.f;
    return inter / ((b.area + a.area) - inter);
}

// det_in: n x 4 x 2 decoded corners (TL, TR, BR, BL) of one component, scores / flat: cell scores and flat cell
// indices. Writes the clipped corners to det_out and the chains (component indices, head first) to chain_idx
// with their lengths in chain_len. Returns the number of chains, or -1 when the Python code must decide.
API int on_seg_component(const float* det_in, const float* scores, const i64* flat, int n, int hori, float xm,
                         float ym, float thr, float* det_out, i64* chain_idx, i64* chain_len) {
    for (int k = 0; k < n; k++) {
        const float* s = det_in + 8 * k;
        float* d = det_out + 8 * k;
        d[0] = np_max(s[0], 0.f);
        d[1] = np_max(s[1], 0.f);
        d[2] = np_min(s[2], xm);
        d[3] = np_max(s[3], 0.f);
        d[4] = np_min(s[4], xm);
        d[5] = np_min(s[5], ym);
        d[6] = np_max(s[6], 0.f);
        d[7] = np_min(s[7], ym);
        if (scores[k] != scores[k]) return -1;
    }
    if (n == 0) return 0;
    std::vector<int> order(n);
    for (int k = 0; k < n; k++) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return flat[a] < flat[b];
    });
    // boxes (min(TL.x, BL.x), min(TL.y, TR.y), max(TR.x, BR.x), max(BR.y, BL.y)) and the greedy NMS
    std::vector<float> bx(4 * (size_t)n);
    for (int k = 0; k < n; k++) {
        const float* d = det_out + 8 * k;
        bx[4 * k] = np_min(d[0], d[6]);
        bx[4 * k + 1] = np_min(d[1], d[3]);
        bx[4 * k + 2] = np_max(d[2], d[4]);
        bx[4 * k + 3] = np_max(d[5], d[7]);
    }
    std::vector<char> sup(n, 0);
    std::vector<int> kept;
    for (int i = 0; i < n; i++) {
        if (sup[i]) continue;
        kept.push_back(order[i]);
        const float* B = &bx[4 * (size_t)order[i]];
        float ix0 = B[0], iy0 = B[1], ix1 = B[2], iy1 = B[3];
        float ai = ((ix1 - ix0) + 1.f) * ((iy1 - iy0) + 1.f);
        for (int j = i + 1; j < n; j++) {
            if (sup[j]) continue;
            const float* J = &bx[4 * (size_t)order[j]];
            float jx0 = J[0], jy0 = J[1], jx1 = J[2], jy1 = J[3];
            if (ix0 > jx1 || iy0 > jy1 || jx0 > ix1 || jy0 > iy1) continue;
            float mx0 = jx0 > ix0 ? jx0 : ix0;
            float my0 = jy0 > iy0 ? jy0 : iy0;
            float nx1 = ix1 > jx1 ? jx1 : ix1;
            float ny1 = iy1 > jy1 ? jy1 : iy1;
            float iw = (nx1 - mx0) + 1.f;
            iw = iw > 0.f ? iw : 0.f;
            float ih = (ny1 - my0) + 1.f;
            ih = ih > 0.f ? ih : 0.f;
            float inter = iw * ih;
            float aj = ((jx1 - jx0) + 1.f) * ((jy1 - jy0) + 1.f);
            if (inter / ((aj + ai) - inter) >= thr) sup[j] = 1;
        }
    }
    int m = (int)kept.size();
    std::vector<SNode> nodes(m);
    for (int i = 0; i < m; i++) {
        SNode& nd = nodes[i];
        const float* d = det_out + 8 * kept[i];
        for (int v = 0; v < 4; v++) {
            nd.c[v][0] = d[2 * v];
            nd.c[v][1] = d[2 * v + 1];
        }
        const float* B = &bx[4 * (size_t)kept[i]];
        nd.x0 = B[0];
        nd.y0 = B[1];
        nd.x1 = B[2];
        nd.y1 = B[3];
        float tlx = d[0], tly = d[1], trx = d[2], try_ = d[3], brx = d[4], bry = d[5], blx = d[6], bly = d[7];
        nd.cx = (((tlx + trx) + brx) + blx) * 0.25f;
        nd.cy = (((tly + try_) + bry) + bly) * 0.25f;
        if (hori)
            nd.slope = ((bry + try_) * 0.5f - (bly + tly) * 0.5f) / ((brx + trx) * 0.5f - (tlx + blx) * 0.5f);
        else
            nd.slope = ((brx + blx) * 0.5f - (tlx + trx) * 0.5f) / ((bly + bry) * 0.5f - (tly + try_) * 0.5f);
        float X[4] = {tlx, trx, brx, blx}, Y[4] = {tly, try_, bry, bly};
        nd.area = std::fabs(poly_area_f(X, Y, 4));
    }
    if (m == 1) {
        chain_idx[0] = kept[0];
        chain_len[0] = 1;
        return 1;
    }
    // visit order: stable ascending left (top) edge midpoint
    std::vector<float> key(m);
    for (int i = 0; i < m; i++) {
        key[i] = hori ? (nodes[i].c[3][0] + nodes[i].c[0][0]) * 0.5f : (nodes[i].c[1][1] + nodes[i].c[0][1]) * 0.5f;
        if (key[i] != key[i]) return -1;
    }
    std::vector<int> vis(m);
    for (int i = 0; i < m; i++) vis[i] = i;
    std::stable_sort(vis.begin(), vis.end(), [&](int a, int b) { return key[a] < key[b]; });
    auto slope_to = [&](const SNode& a, const SNode& b) -> float {
        if (hori) return a.cx == b.cx ? FLT_MAX : (a.cy - b.cy) / (a.cx - b.cx);
        return a.cy == b.cy ? FLT_MAX : (a.cx - b.cx) / (a.cy - b.cy);
    };
    std::vector<int> NEXT(m, -1), PREV(m, -1);
    std::vector<float> row;
    for (int pos = 0; pos + 1 < m; pos++) {
        int i = vis[pos];
        const SNode& I = nodes[i];
        int r = m - pos - 1;
        row.resize(r);
        bool hasnan = false;
        for (int t = 0; t < r; t++) {
            row[t] = seg_affinity(I, nodes[vis[pos + 1 + t]]);
            if (row[t] != row[t]) hasnan = true;
        }
        float best, sec;
        int bi, si;
        if (hasnan) {
            best = sec = -FLT_MAX;
            bi = si = -1;
            for (int t = 0; t < r; t++) {
                float a = row[t];
                if (a > best) {
                    sec = best;
                    si = bi;
                    best = a;
                    bi = vis[pos + 1 + t];
                } else if (a > sec) {
                    sec = a;
                    si = vis[pos + 1 + t];
                }
            }
        } else {
            int t1 = 0;
            for (int t = 1; t < r; t++)
                if (row[t] > row[t1]) t1 = t;
            best = row[t1];
            bi = vis[pos + 1 + t1];
            sec = -FLT_MAX;
            si = -1;
            if (r > 1) {
                row[t1] = -INFINITY;
                int t2 = 0;
                for (int t = 1; t < r; t++)
                    if (row[t] > row[t2]) t2 = t;
                sec = row[t2];
                si = vis[pos + 1 + t2];
            }
        }
        int j = bi;
        if (si >= 0) {
            const SNode &Bn = nodes[bi], &Sn = nodes[si];
            float s_b = slope_to(I, Bn), s_s = slope_to(I, Sn);
            int by_slope = std::fabs(I.slope - s_s) >= std::fabs(I.slope - s_b) ? bi : si;
            if (best >= F_015 && sec >= F_015 && best - sec < F_015) {
                j = by_slope;
            } else if (best < F_001) {
                if (std::fabs(s_b - s_s) <= F_015) {
                    float db = (I.cy - Bn.cy) * (I.cy - Bn.cy) + (I.cx - Bn.cx) * (I.cx - Bn.cx);
                    float ds = (I.cy - Sn.cy) * (I.cy - Sn.cy) + (I.cx - Sn.cx) * (I.cx - Sn.cx);
                    j = ds >= db ? bi : si;
                } else {
                    j = by_slope;
                }
            } else if (!(best > 0.f)) {
                continue;
            }
        }
        if (j < 0) return -1;
        if (PREV[j] >= 0) {
            int p = PREV[j];
            const SNode& J = nodes[j];
            float d_pj = std::fabs(J.slope - slope_to(nodes[p], J));
            float d_ij = std::fabs(J.slope - slope_to(I, J));
            if (!(d_pj >= d_ij)) continue;
            NEXT[i] = j;
            PREV[j] = i;
            if (d_pj < F_015 && PREV[i] < 0) {
                NEXT[p] = i;
                PREV[i] = p;
            } else {
                NEXT[p] = -1;
            }
        } else {
            NEXT[i] = j;
            PREV[j] = i;
        }
    }
    int nc = 0;
    i64 at = 0;
    for (int k = 0; k < m; k++) {
        if (PREV[k] >= 0 || NEXT[k] < 0) continue;
        i64 len = 0;
        for (int c = k; c >= 0; c = NEXT[c]) {
            if (len >= m) return -1;  // a cycle: leave it to Python
            chain_idx[at + len] = kept[c];
            len++;
        }
        at += len;
        chain_len[nc++] = len;
    }
    return nc;
}

// ------------------------------------------------------------------ dll_lsq (0x58a380)
// Returns 0 with out[0..deg] set, or 1 when the normal equations are singular (the Python code solves it).
API int on_lsq(const double* x, const double* y, int n, int deg, float* out) {
    int d = std::min(deg, n - 1), m = d + 1;
    for (int i = 0; i <= deg; i++) out[i] = 0.f;
    if (m <= 0) return 0;
    double M[8][8], b[8];
    int pm[8];
    if (m > 8) return 1;
    std::vector<double> A((size_t)n * m);
    for (int k = 0; k < n; k++) {
        double v = 1.0;
        for (int i = 0; i < m; i++) {
            A[(size_t)k * m + i] = v;
            v = v * x[k];
        }
    }
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < m; j++) {
            double s = 0.0;
            for (int k = 0; k < n; k++) s = s + A[(size_t)k * m + i] * A[(size_t)k * m + j];
            M[i][j] = s;
        }
        double s = 0.0;
        for (int k = 0; k < n; k++) s = s + A[(size_t)k * m + i] * y[k];
        b[i] = s;
    }
    bool singular = false;
    for (int i = 0; i < m; i++) pm[i] = i;
    for (int i = 0; i < m; i++) {
        int p = i;
        double best = -1.0;
        for (int k = i; k < m; k++)
            if (std::fabs(M[k][i]) > best) {
                best = std::fabs(M[k][i]);
                p = k;
            }
        if (M[p][i] != 0.0) {
            if (p != i) {
                pm[i] = p;
                for (int j = 0; j < m; j++) std::swap(M[p][j], M[i][j]);
            }
            double r = 1.0 / M[i][i];
            for (int k = i + 1; k < m; k++) M[k][i] = r * M[k][i];
        } else {
            singular = true;
        }
        for (int k = i + 1; k < m; k++)
            for (int j = i + 1; j < m; j++) M[k][j] = M[k][j] - M[k][i] * M[i][j];
    }
    if (singular) return 1;
    for (int i = 0; i < m; i++)
        if (pm[i] != i) std::swap(b[i], b[pm[i]]);
    for (int i = 0; i < m; i++) {
        double t = b[i];
        if (t != 0.0)
            for (int k = i + 1; k < m; k++) b[k] = b[k] - M[k][i] * t;
    }
    for (int i = m - 1; i >= 0; i--) {
        b[i] = b[i] / M[i][i];
        double t = b[i];
        if (t != 0.0)
            for (int k = i - 1; k >= 0; k--) b[k] = b[k] - M[k][i] * t;
    }
    for (int i = 0; i < m; i++) out[i] = (float)b[i];
    return 0;
}

// dll_lsq's SVD path (np.linalg.lstsq of the Vandermonde system) for a fit whose normal equations on_lsq finds
// singular: fewer distinct x values than coefficients (a SegLink segment whose two top corners share x). The minimum-
// norm least squares solution passes through the mean y of each distinct x: c = V^T (V V^T)^-1 ybar, V the
// Vandermonde rows of the distinct x. Two points at x = 0 take LAPACK dgelsd's own steps (Householder, then the
// bidiagonal solve), since the plain mean can round the other way in float32. Equal to the float32 lstsq result on
// every one of 2e5 random cases of these shapes (research/port/M5_RELEASE.md). 1: not such a system (the caller's
// fallback). Used by the full C++ engine only: the Python engine keeps its own lstsq call.
static int lsq_minnorm(const double* x, const double* y, int n, int deg, float* out) {
    int m = std::min(deg, n - 1) + 1;
    for (int i = 0; i <= deg; i++) out[i] = 0.f;
    if (m <= 0 || m > 8) return 1;
    double xs[8], ys[8];
    int cnt[8], r = 0;
    for (int k = 0; k < n; k++) {
        int j = 0;
        while (j < r && xs[j] != x[k]) j++;
        if (j == r) {
            if (r == m) return 1;
            xs[r] = x[k], ys[r] = 0.0, cnt[r] = 0, r++;
        }
        ys[j] = ys[j] + y[k];
        cnt[j]++;
    }
    if (r >= m) return 1;
    if (n == 2 && m == 2 && x[0] == 0.0) {  // dgelsd on [[1, 0], [1, 0]]
        double beta = -(1.0 * std::sqrt(1.0 + 1.0));  // dlarfg: -dlapy2(1, 1)
        double tau = (beta - 1.0) / beta, v2 = 1.0 * (1.0 / (1.0 - beta));
        double w = y[0] + v2 * y[1];
        double b1 = y[0] - tau * w;
        out[0] = (float)(-b1 * (1.0 / -beta));
        return 0;
    }
    double V[8][8], G[8][8], z[8];
    for (int a = 0; a < r; a++) {
        double p = 1.0;
        for (int i = 0; i < m; i++) V[a][i] = p, p = p * xs[a];
        z[a] = ys[a] / (double)cnt[a];
    }
    for (int a = 0; a < r; a++)
        for (int b = 0; b < r; b++) {
            double s = 0.0;
            for (int i = 0; i < m; i++) s = s + V[a][i] * V[b][i];
            G[a][b] = s;
        }
    for (int i = 0; i < r; i++) {  // Gaussian elimination, partial pivoting
        int p = i;
        for (int k = i + 1; k < r; k++)
            if (std::fabs(G[k][i]) > std::fabs(G[p][i])) p = k;
        if (G[p][i] == 0.0) return 1;
        if (p != i) {
            for (int j = 0; j < r; j++) std::swap(G[p][j], G[i][j]);
            std::swap(z[p], z[i]);
        }
        for (int k = i + 1; k < r; k++) {
            double f = G[k][i] / G[i][i];
            for (int j = i; j < r; j++) G[k][j] = G[k][j] - f * G[i][j];
            z[k] = z[k] - f * z[i];
        }
    }
    for (int i = r - 1; i >= 0; i--) {
        double s = z[i];
        for (int j = i + 1; j < r; j++) s = s - G[i][j] * z[j];
        z[i] = s / G[i][i];
    }
    for (int i = 0; i < m; i++) {
        double s = 0.0;
        for (int a = 0; a < r; a++) s = s + V[a][i] * z[a];
        if (!std::isfinite(s)) return 1;
        out[i] = (float)s;
    }
    return 0;
}

// on_lsq, then lsq_minnorm where the normal equations are singular (when svd is set)
static int lsq_fit(const double* x, const double* y, int n, int deg, float* out, bool svd) {
    int r = on_lsq(x, y, n, deg, out);
    if (r != 0 && svd) r = lsq_minnorm(x, y, n, deg, out);
    return r;
}

// ------------------------------------------------------------------ line polygon overlap (_inter_area)
static double area2_d(const double* X, const double* Y, int n) {
    if (n < 3) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        int j = (i + 1) % n;
        s += X[i] * Y[j] - X[j] * Y[i];
    }
    return s;
}

// _clip_area: area of triangle `sub` clipped by triangle `clip` (double, Sutherland-Hodgman).
static double clip_area_d(const double* sub, const double* clip) {
    double px[32], py[32], ox[32], oy[32];
    int n = 3;
    for (int i = 0; i < 3; i++) {
        px[i] = sub[2 * i];
        py[i] = sub[2 * i + 1];
    }
    double cx[3] = {clip[0], clip[2], clip[4]}, cy[3] = {clip[1], clip[3], clip[5]};
    double sgn = area2_d(cx, cy, 3) >= 0 ? 1.0 : -1.0;
    bool side[32];
    for (int i = 0; i < 3; i++) {
        double ax = clip[2 * i], ay = clip[2 * i + 1], bx = clip[2 * ((i + 1) % 3)], by = clip[2 * ((i + 1) % 3) + 1];
        if (n == 0) return 0.0;
        for (int j = 0; j < n; j++) side[j] = sgn * ((bx - ax) * (py[j] - ay) - (by - ay) * (px[j] - ax)) >= 0;
        int m = 0;
        for (int j = 0; j < n; j++) {
            int q = (j + 1) % n;
            if (side[j]) {
                ox[m] = px[j];
                oy[m] = py[j];
                m++;
            }
            if (side[j] != side[q]) {
                double dx = px[q] - px[j], dy = py[q] - py[j], ex = bx - ax, ey = by - ay;
                double den = dx * ey - dy * ex;
                if (den != 0) {
                    double t = ((ax - px[j]) * ey - (ay - py[j]) * ex) / den;
                    ox[m] = px[j] + t * dx;
                    oy[m] = py[j] + t * dy;
                    m++;
                }
            }
        }
        for (int j = 0; j < m; j++) {
            px[j] = ox[j];
            py[j] = oy[j];
        }
        n = m;
    }
    return std::fabs(area2_d(px, py, n)) / 2;
}

// _inter_area over two lines' triangle lists (k x 3 x 2 doubles, orientation flags).
API double on_inter_area(const double* ta, const u8* fa, int ka, const double* tb, const u8* fb, int kb) {
    double tot = 0.0;
    for (int i = 0; i < ka; i++)
        for (int j = 0; j < kb; j++) {
            double v = clip_area_d(ta + 6 * i, tb + 6 * j);
            tot = fa[i] == fb[j] ? tot + v : tot - v;
        }
    return tot;
}

// ------------------------------------------------------------------ OpenCV geometry used by rectify_polygon
// cv::getAffineTransform: the 6x6 system solved by cv::solve(DECOMP_LU) = hal::LU64f (LUImpl, eps DBL_EPSILON*100).
static bool cv_affine3(const float src[3][2], const float dst[3][2], double M[6]) {
    double a[36], b[6];
    for (int i = 0; i < 3; i++) {
        int j = i * 12, k = i * 12 + 6;
        a[j] = a[k + 3] = src[i][0];
        a[j + 1] = a[k + 4] = src[i][1];
        a[j + 2] = a[k + 5] = 1;
        a[j + 3] = a[j + 4] = a[j + 5] = 0;
        a[k] = a[k + 1] = a[k + 2] = 0;
        b[i * 2] = dst[i][0];
        b[i * 2 + 1] = dst[i][1];
    }
    const int m = 6;
    const double eps = DBL_EPSILON * 100;
    for (int i = 0; i < m; i++) {
        int k = i;
        for (int j = i + 1; j < m; j++)
            if (std::fabs(a[j * m + i]) > std::fabs(a[k * m + i])) k = j;
        if (std::fabs(a[k * m + i]) < eps) {
            for (int q = 0; q < 6; q++) M[q] = 0;
            return false;
        }
        if (k != i) {
            for (int j = i; j < m; j++) std::swap(a[i * m + j], a[k * m + j]);
            std::swap(b[i], b[k]);
        }
        double d = -1 / a[i * m + i];
        for (int j = i + 1; j < m; j++) {
            double alpha = a[j * m + i] * d;
            for (int q = i + 1; q < m; q++) a[j * m + q] += alpha * a[i * m + q];
            b[j] += alpha * b[i];
        }
    }
    for (int i = m - 1; i >= 0; i--) {
        double s = b[i];
        for (int q = i + 1; q < m; q++) s -= a[i * m + q] * b[q];
        b[i] = s / a[i * m + i];
    }
    for (int q = 0; q < 6; q++) M[q] = b[q];
    return true;
}

API int on_affine3(const float* src, const float* dst, double* M) {
    float s[3][2], d[3][2];
    for (int i = 0; i < 3; i++) {
        s[i][0] = src[2 * i];
        s[i][1] = src[2 * i + 1];
        d[i][0] = dst[2 * i];
        d[i][1] = dst[2 * i + 1];
    }
    return cv_affine3(s, d, M) ? 1 : 0;
}

// cv::LineIterator (8-connected, left to right) over an image of size w x h, calling put(x, y).
static bool clip_line(int w, int h, i64& x1, i64& y1, i64& x2, i64& y2) {
    // cv::clipLine(Size2l, Point2l&, Point2l&)
    i64 right = w - 1, bottom = h - 1;
    if (w <= 0 || h <= 0) return false;
    int c1 = (x1 < 0) + (x1 > right) * 2 + (y1 < 0) * 4 + (y1 > bottom) * 8;
    int c2 = (x2 < 0) + (x2 > right) * 2 + (y2 < 0) * 4 + (y2 > bottom) * 8;
    if ((c1 & c2) == 0 && (c1 | c2) != 0) {
        i64 a;
        if (c1 & 12) {
            a = c1 < 8 ? 0 : bottom;
            x1 += (i64)((double)(a - y1) * (x2 - x1) / (y2 - y1));
            y1 = a;
            c1 = (x1 < 0) + (x1 > right) * 2;
        }
        if (c2 & 12) {
            a = c2 < 8 ? 0 : bottom;
            x2 += (i64)((double)(a - y2) * (x2 - x1) / (y2 - y1));
            y2 = a;
            c2 = (x2 < 0) + (x2 > right) * 2;
        }
        if ((c1 & c2) == 0 && (c1 | c2) != 0) {
            if (c1) {
                a = c1 == 1 ? 0 : right;
                y1 += (i64)((double)(a - x1) * (y2 - y1) / (x2 - x1));
                x1 = a;
                c1 = 0;
            }
            if (c2) {
                a = c2 == 1 ? 0 : right;
                y2 += (i64)((double)(a - x2) * (y2 - y1) / (x2 - x1));
                x2 = a;
                c2 = 0;
            }
        }
    }
    return (c1 | c2) == 0;
}

template <class Put>
static void cv_line8(int w, int h, int x1, int y1, int x2, int y2, Put put) {
    if ((unsigned)x1 >= (unsigned)w || (unsigned)x2 >= (unsigned)w || (unsigned)y1 >= (unsigned)h ||
        (unsigned)y2 >= (unsigned)h) {
        i64 X1 = x1, Y1 = y1, X2 = x2, Y2 = y2;
        if (!clip_line(w, h, X1, Y1, X2, Y2)) return;
        x1 = (int)X1;
        y1 = (int)Y1;
        x2 = (int)X2;
        y2 = (int)Y2;
    }
    int delta_x = 1, delta_y = 1;
    int dx = x2 - x1, dy = y2 - y1;
    if (dx < 0) {
        dx = -dx;
        dy = -dy;
        std::swap(x1, x2);
        std::swap(y1, y2);
    }
    if (dy < 0) {
        dy = -dy;
        delta_y = -1;
    }
    bool vert = dy > dx;
    if (vert) {
        std::swap(dx, dy);
        std::swap(delta_x, delta_y);
    }
    int err = dx - (dy + dy), plusDelta = dx + dx, minusDelta = -(dy + dy);
    int minusShift = delta_x, plusShift = 0, minusStep = 0, plusStep = delta_y;
    int count = dx + 1;
    if (vert) {
        std::swap(plusStep, plusShift);
        std::swap(minusStep, minusShift);
    }
    int px = x1, py = y1;
    for (int i = 0; i < count; i++) {
        put(px, py);
        int mask = err < 0 ? -1 : 0;
        err += minusDelta + (plusDelta & mask);
        px += minusShift + (plusShift & mask);
        py += minusStep + (plusStep & mask);
    }
}

// cv::fillConvexPoly(img, pts, 1, LINE_8, shift 0) on a w x h uint8 mask.
// Returns false (mask unusable) if a pixel would fall outside the mask.
static bool cv_fill_convex(u8* img, int w, int h, const int* vx, const int* vy, int npts) {
    bool bad = false;
    const int XY_SHIFT = 16;
    const i64 XY_ONE = (i64)1 << XY_SHIFT;
    auto hline = [&](int y, int a, int b) {
        if (y < 0 || y >= h || a < 0 || b >= w) {
            bad = true;
            return;
        }
        for (int x = a; x <= b; x++) img[(i64)y * w + x] = 1;
    };
    struct Edge {
        int idx, di;
        i64 x, dx;
        int ye;
    } edge[2];
    int delta = 0;  // 1 << shift >> 1 with shift 0
    int i, y, imin = 0;
    int edges = npts;
    i64 xmin, xmax, ymin, ymax;
    i64 delta1 = XY_ONE >> 1, delta2 = XY_ONE >> 1;
    i64 p0x = (i64)vx[npts - 1] << XY_SHIFT, p0y = (i64)vy[npts - 1] << XY_SHIFT;
    xmin = xmax = vx[0];
    ymin = ymax = vy[0];
    for (i = 0; i < npts; i++) {
        i64 px = vx[i], py = vy[i];
        if (py < ymin) {
            ymin = py;
            imin = i;
        }
        ymax = std::max(ymax, py);
        xmax = std::max(xmax, px);
        xmin = std::min(xmin, px);
        px <<= XY_SHIFT;
        py <<= XY_SHIFT;
        cv_line8(w, h, (int)(p0x >> XY_SHIFT), (int)(p0y >> XY_SHIFT), (int)(px >> XY_SHIFT), (int)(py >> XY_SHIFT),
                 [&](int x, int yy) {
                     if ((unsigned)x < (unsigned)w && (unsigned)yy < (unsigned)h)
                         img[(i64)yy * w + x] = 1;
                     else
                         bad = true;
                 });
        p0x = px;
        p0y = py;
    }
    xmin = (xmin + delta) >> 0;
    xmax = (xmax + delta) >> 0;
    ymin = (ymin + delta) >> 0;
    ymax = (ymax + delta) >> 0;
    if (npts < 3 || (int)xmax < 0 || (int)ymax < 0 || (int)xmin >= w || (int)ymin >= h) return !bad;
    ymax = std::min<i64>(ymax, h - 1);
    edge[0].idx = edge[1].idx = imin;
    edge[0].ye = edge[1].ye = y = (int)ymin;
    edge[0].di = 1;
    edge[1].di = npts - 1;
    edge[0].x = edge[1].x = -XY_ONE;
    edge[0].dx = edge[1].dx = 0;
    do {
        if (y < (int)ymax || y == (int)ymin || true) {
            for (i = 0; i < 2; i++) {
                if (y >= edge[i].ye) {
                    int idx0 = edge[i].idx, di = edge[i].di;
                    int idx = idx0 + di;
                    if (idx >= npts) idx -= npts;
                    int ty = 0;
                    for (; edges-- > 0;) {
                        ty = (int)(((i64)vy[idx] + delta) >> 0);
                        if (ty > y) {
                            i64 xs = (i64)vx[idx0] << XY_SHIFT;
                            i64 xe = (i64)vx[idx] << XY_SHIFT;
                            edge[i].ye = ty;
                            edge[i].dx = ((xe - xs) * 2 + ((i64)ty - y)) / (2 * ((i64)ty - y));
                            edge[i].x = xs;
                            edge[i].idx = idx;
                            break;
                        }
                        idx0 = idx;
                        idx += di;
                        if (idx >= npts) idx -= npts;
                    }
                }
            }
        }
        if (edges < 0) break;
        if (y >= 0) {
            int left = 0, right = 1;
            if (edge[0].x > edge[1].x) {
                left = 1;
                right = 0;
            }
            int xx1 = (int)((edge[left].x + delta1) >> XY_SHIFT);
            int xx2 = (int)((edge[right].x + delta2) >> XY_SHIFT);
            if (xx2 >= 0 && xx1 < w) {
                if (xx1 < 0) xx1 = 0;
                if (xx2 >= w) xx2 = w - 1;
                hline(y, xx1, xx2);
            }
        }
        edge[0].x += edge[0].dx;
        edge[1].x += edge[1].dx;
    } while (++y <= (int)ymax);
    return !bad;
}

API int on_fill_tri(u8* img, int w, int h, const int* pts) {
    int vx[3] = {pts[0], pts[2], pts[4]}, vy[3] = {pts[1], pts[3], pts[5]};
    return cv_fill_convex(img, w, h, vx, vy, 3) ? 1 : 0;
}

// ------------------------------------------------------------------ word features (0x51d910)
// _rejection_features_line: the 21 float32 features of every word of a line. P: m x 4 [p, q1, q2, q3] of all
// characters in order; lens: characters per word; nbv[i] = 0 for an empty n-best, else (nbm, nbf, nbd) =
// (matched, first, dist); dist2: byte edit distance of the word and its characters' best entries.
API int on_rej_features(const float* P, int m, const i64* lens, int nw, const float* nbm, const float* nbf,
                        const i64* nbd, const u8* nbv, const i64* dist2, float logf_floor, float* out) {
    std::vector<int> st(nw + 1, 0);
    for (int i = 0; i < nw; i++) {
        if (lens[i] < 0) return -1;
        st[i + 1] = st[i] + (int)lens[i];
    }
    if (st[nw] != m) return -1;
    const float e6 = (float)1e-6, e9 = (float)1e-9;
    for (int i = 0; i < nw; i++) {
        float n = (float)lens[i];
        float hist[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        float mn = 1.0f;
        float S[5] = {0, 0, 0, 0, 0};
        for (int c = st[i]; c < st[i + 1]; c++) {
            const float* r = P + 4 * (i64)c;
            float p = r[0], q1 = r[1], q2 = r[2], q3 = r[3];
            bool low = e6 > p;
            float pc = low ? e6 : p;
            int k = 0;
            if (!low) {
                double d = (double)pc / 0.1;
                i64 kk = (d >= -9.2e18 && d <= 9.2e18) ? (i64)d : INT64_MIN;  // numpy: NaN / inf -> INT64_MIN
                k = kk < 0 ? 0 : kk > 9 ? 9 : (int)kk;
            }
            hist[k] += 1.0f;
            if (!(pc > mn)) mn = pc;
            float lp = p > e9 ? dll_logf(p) : logf_floor;
            float a1 = q1 > e9 ? dll_logf(1.0f - q1) + lp : lp;
            float a2 = q2 > e9 ? dll_logf(1.0f - q2) + lp : lp;
            float a3 = q3 > e9 ? dll_logf(1.0f - q3) + lp : lp;
            S[0] = S[0] + pc / n;
            S[1] = S[1] + lp;
            S[2] = S[2] + a3;
            S[3] = S[3] + a1;
            S[4] = S[4] + a2;
        }
        float f1, f2, f4;
        if (!nbv[i]) {
            f1 = -10.0f;
            f2 = 1.0f;
            f4 = -10.0f;
        } else {
            f1 = nbm[i] / n;
            f2 = (float)(-((double)nbd[i] / (double)n));
            f4 = (nbm[i] - nbf[i]) / n;
        }
        float* o = out + 21 * (i64)i;
        o[0] = dll_logf(n);
        o[1] = f1;
        o[2] = f2;
        o[3] = -((float)dist2[i] / n);
        o[4] = f4;
        o[5] = S[1] / n;
        o[6] = S[2] / n;
        o[7] = S[3] / n;
        o[8] = S[4] / n;
        o[9] = dll_logf(mn);
        o[10] = dll_logf(S[0]);
        for (int b = 0; b < 10; b++) o[11 + b] = -(hist[b] / n);
    }
    return 0;
}

// Byte edit distance (_levenshtein / 0x51f160).
API int on_levenshtein(const char* a, int la, const char* b, int lb) {
    int buf[256];
    std::vector<int> big;
    int* d = buf;
    if (lb + 1 > 256) {
        big.resize(lb + 1);
        d = big.data();
    }
    for (int j = 0; j <= lb; j++) d[j] = j;
    for (int i = 1; i <= la; i++) {
        int prev = d[0];
        d[0] = i;
        for (int j = 1; j <= lb; j++) {
            int cur = d[j];
            int v = std::min(std::min(d[j] + 1, d[j - 1] + 1), prev + (a[i - 1] != b[j - 1]));
            prev = cur;
            d[j] = v;
        }
    }
    return d[lb];
}

// PieceMapper.map over m points: crop (x, y) -> image, through the inverse warp of the triangle it falls in.
// Returns -1 (Python path) when the Python code would index past the triangle list.
API int on_piece_map(const float* tris, const float* inv, int n, float x0, float y0, const float* pts, int m,
                     float* out) {
    if (n <= 0) return -1;
    for (int k = 0; k < m; k++) {
        float x = pts[2 * k], y = pts[2 * k + 1];
        int idx = std::max(n - 2, 0);
        for (int i = 0; i < n; i++)
            if (tris[6 * i + 2] >= x) {
                idx = i;
                break;
            }
        const float* d = tris + 6 * idx;
        float yl = ((d[5] - d[1]) * (d[2] - x)) / (d[2] - d[0]);
        int ti = y > yl ? idx + 1 : idx;
        if (ti >= n) return -1;
        const float* t = inv + 10 * ti;
        float xp = (x - t[8]) - t[4], yp = (y - t[9]) - t[5];
        out[2 * k] = ((yp * t[1] + xp * t[0]) + t[6]) + x0;
        out[2 * k + 1] = ((yp * t[3] + xp * t[2]) + t[7]) + y0;
    }
    return 0;
}

// ------------------------------------------------------------------ recognizer output (T x C log probs)
// trash_to_space in place (tr >= 0): the trash column leaves every frame (-FLT_MAX); where it was the frame's best
// (no class strictly above it, np.max semantics: a NaN row max moves nothing) its value replaces the space's.
// Then am[t] = np.argmax of the row (first maximum; the first NaN if there is one).
// Row maximum ignoring NaN (exact: max does not round) and whether the row holds a NaN.
static inline float row_max(const float* r, int C, bool& nan) {
    int c = 0;
    float mx = -INFINITY;
    bool un = false;
#if defined(_M_X64) || defined(__x86_64__)
    __m128 m0 = _mm_set1_ps(-INFINITY), m1 = m0, u0 = _mm_setzero_ps(), u1 = u0;
    for (; c + 8 <= C; c += 8) {
        __m128 v0 = _mm_loadu_ps(r + c), v1 = _mm_loadu_ps(r + c + 4);
        u0 = _mm_or_ps(u0, _mm_cmpunord_ps(v0, v0));
        u1 = _mm_or_ps(u1, _mm_cmpunord_ps(v1, v1));
        m0 = _mm_max_ps(m0, v0);
        m1 = _mm_max_ps(m1, v1);
    }
    m0 = _mm_max_ps(m0, m1);
    float t[4];
    _mm_storeu_ps(t, m0);
    for (int i = 0; i < 4; i++) mx = t[i] > mx ? t[i] : mx;
    un = _mm_movemask_ps(_mm_or_ps(u0, u1)) != 0;
#endif
    for (; c < C; c++) {
        float v = r[c];
        if (v != v)
            un = true;
        else if (v > mx)
            mx = v;
    }
    nan = un;
    return mx;
}

API void on_trash_argmax(float* lp, int T, int C, int tr, int space, i64* am) {
    for (int t = 0; t < T; t++) {
        float* row = lp + (i64)t * C;
        bool nan;
        float top;
        if (tr >= 0) {
            float col = row[tr];
            row[tr] = -FLT_MAX;
            top = row_max(row, C, nan);
            // np.max is NaN when the row holds one, and nothing is moved then
            if (!nan && col >= top) {
                row[space] = col;
                top = col;
            }
        } else {
            top = row_max(row, C, nan);
        }
        i64 best = 0;
        if (nan) {  // np.argmax: the first NaN
            for (int c = 0; c < C; c++)
                if (row[c] != row[c]) {
                    best = c;
                    break;
                }
        } else {  // the first maximum
            for (int c = 0; c < C; c++)
                if (row[c] == top) {
                    best = c;
                    break;
                }
        }
        am[t] = best;
    }
}

// Greedy CTC runs over am (per-frame argmax): frames whose fold[am] is `blank` end a run; a run is a maximal span
// of one fold value. Per run: first / last frame and its strongest id (strictly larger log prob replaces).
API int on_ctc_runs(const i64* am, const float* lp, int T, int C, const i64* fold, i64 blank, i64* rs, i64* re,
                    i64* rid) {
    int n = 0;
    bool have = false;
    i64 prev = 0;
    float bv = 0.0f;
    for (int t = 0; t < T; t++) {
        i64 b = am[t];
        i64 g = fold[b];
        if (g == blank) {
            have = false;
            continue;
        }
        float v = lp[(i64)t * C + b];
        if (!have || g != prev) {
            rs[n] = t;
            re[n] = t;
            rid[n] = b;
            bv = v;
            n++;
        } else {
            re[n - 1] = t;
            if (v > bv) {
                rid[n - 1] = b;
                bv = v;
            }
        }
        prev = g;
        have = true;
    }
    return n;
}

// _char_stats (0x4fa970): per character (group g, frames a..b) the map key -> sum over its frames' lattice entries of
// expf(value) / frames, keys in first-appearance order. pq[c] = [p (the character's own group key), q1 (blank),
// q2 (space), q3 (largest other key, from 0)]; top[c] = the key of the strictly largest positive sum, -1 if none.
// Returns -2 when some character has two keys tied for largest (the MSVC map order decides: Python path).
API int on_char_stats(const i64* starts, const i64* keys, const float* ev, int T, const i64* cg, const i64* ca,
                      const i64* cb, int nc, const i64* rep, int nrep, i64 blank, i64 space, float* pq, i64* top) {
    std::vector<i64> uk;
    std::vector<float> us;
    for (int c = 0; c < nc; c++) {
        i64 a = ca[c], b = cb[c], g = cg[c];
        if (a < 0 || b < a || b >= T || g < 0 || g >= nrep) return -1;
        float fr = (float)(b - a + 1);
        uk.clear();
        us.clear();
        for (i64 i = starts[a]; i < starts[b + 1]; i++) {
            float x = ev[i] / fr;
            i64 k = keys[i];
            size_t j = 0;
            while (j < uk.size() && uk[j] != k) j++;
            if (j == uk.size()) {
                uk.push_back(k);
                us.push_back(0.0f);
            }
            us[j] = us[j] + x;
        }
        i64 r = rep[g];
        float p = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, mx = 0.0f;
        for (size_t j = 0; j < uk.size(); j++) {
            float s = us[j];
            if (uk[j] == r) p = s;
            if (uk[j] == blank) q1 = s;
            if (uk[j] == space) q2 = s;
            q3 = np_max(q3, uk[j] != r ? s : 0.0f);
            mx = np_max(mx, s);
        }
        int nwin = 0;
        i64 t = -1;
        for (size_t j = 0; j < uk.size(); j++)
            if (us[j] == mx && us[j] > 0.0f) {
                nwin++;
                t = uk[j];
            }
        if (nwin > 1) return -2;
        float* o = pq + 4 * (i64)c;
        o[0] = p;
        o[1] = q1;
        o[2] = q2;
        o[3] = q3;
        top[c] = t;
    }
    return 0;
}

// ------------------------------------------------------------------ numpy float64 reductions
// np.add.reduce on float64: pairwise summation (blocks of 8 accumulators up to 128 elements, halves above),
// added to the reduction's initial value.
static double pw_sum(const double* a, i64 n, i64 s, double z) {
    if (n < 8) {
        double r = z;
        for (i64 i = 0; i < n; i++) r += a[i * s];
        return r;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j * s];
        i64 i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * s];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * s];
        return res;
    }
    i64 n2 = n / 2;
    n2 -= n2 % 8;
    return pw_sum(a, n2, s, z) + pw_sum(a + n2 * s, n - n2, s, z);
}

static inline double np_sum(const double* a, i64 n, i64 s) { return 0.0 + pw_sum(a, n, s, 0.0); }

// np.clip(x, lo, hi) on float32 (NaN passes through; max(-0.0, 0) is +0.0)
static inline float np_clipf(float x, float lo, float hi) {
    float m = x != x ? x : (x > lo ? x : lo);
    return m != m ? m : (m < hi ? m : hi);
}

// _components: linked components of the cells scoring >= sthr (8-neighbours join when either one's link score
// toward the other is >= lthr). cells: flat indices, component by component (ordered by their first cell in
// raster order), raster order inside; start[c]..start[c+1]. Returns the number of components.
API int on_components(const float* sc, const float* lk, int h, int w, float sthr, float lthr, i64* cells, i64* start) {
    static const int NB[8][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}};
    i64 hw = (i64)h * w;
    std::vector<int> par(hw);
    auto find = [&](int v) {
        while (par[v] != v) {
            par[v] = par[par[v]];
            v = par[v];
        }
        return v;
    };
    for (i64 i = 0; i < hw; i++) par[i] = (int)i;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            i64 a = (i64)y * w + x;
            if (!(sc[a] >= sthr)) continue;
            for (int d = 0; d < 4; d++) {
                int ny = y + NB[d][0], nx = x + NB[d][1];
                if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                i64 b = (i64)ny * w + nx;
                if (!(sc[b] >= sthr)) continue;
                if (!(lk[(i64)d * hw + a] >= lthr || lk[(i64)(7 - d) * hw + b] >= lthr)) continue;
                int ra = find((int)a), rb = find((int)b);
                if (ra != rb) par[std::max(ra, rb)] = std::min(ra, rb);
            }
        }
    std::vector<int> cid(hw, -1), cnt;
    std::vector<int> rootc(hw, -1);
    int nc = 0;
    for (i64 a = 0; a < hw; a++) {
        if (!(sc[a] >= sthr)) continue;
        int r = find((int)a);
        if (rootc[r] < 0) {
            rootc[r] = nc++;
            cnt.push_back(0);
        }
        cid[a] = rootc[r];
        cnt[cid[a]]++;
    }
    start[0] = 0;
    for (int c = 0; c < nc; c++) start[c + 1] = start[c] + cnt[c];
    std::vector<i64> pos(start, start + nc);
    for (i64 a = 0; a < hw; a++)
        if (cid[a] >= 0) cells[pos[cid[a]]++] = a;
    return nc;
}

// One SegLink chain -> line candidate (chain_flags' curve test, then make_line: fit_line_polygon, clamp to the
// image, integer box, mean cell score, _line_shape). seg: k x 4 corners (x, y) float32 in image space. check: drop
// a curved polygon (0x59a530). Returns 0 (line written), 1 (curved: no line) or -1 (use the Python path).
// out: up / lo (npts x 2 float32), meta = (npts, n), box = (x0, y0, x1, y1), shape = (area, cx, cy, h), ctr (npts x 2).
// svd: a singular fit takes lsq_minnorm (the full C++ engine) instead of -1 (the Python engine's lstsq).
static int chain_line_impl(const float* seg, int k, int vertical, int check, const float* cs, int ncs, int W, int H,
                           float* up_out, float* lo_out, int* meta, i64* box, float* score, double* shape, double* ctr,
                           bool svd) {
    if (k < 1 || ncs < 1) return -1;
    int m = 2 * k;
    std::vector<double> ux(m), uy(m), lx(m), ly(m);
    for (int s = 0; s < k; s++) {
        const float* q = seg + 8 * (i64)s;  // corners TL, TR, BR, BL as (x, y)
        static const int HU[2] = {0, 1}, HL[2] = {2, 3}, VU[2] = {1, 2}, VL[2] = {3, 0};
        const int* cu = vertical ? VU : HU;
        const int* cl = vertical ? VL : HL;
        for (int j = 0; j < 2; j++) {
            const float* a = q + 2 * cu[j];
            const float* b = q + 2 * cl[j];
            if (vertical) {  // seg[:, [1, 2, 3, 0], ::-1]
                ux[2 * s + j] = a[1];
                uy[2 * s + j] = a[0];
                lx[2 * s + j] = b[1];
                ly[2 * s + j] = b[0];
            } else {
                ux[2 * s + j] = a[0];
                uy[2 * s + j] = a[1];
                lx[2 * s + j] = b[0];
                ly[2 * s + j] = b[1];
            }
        }
    }
    float cu[3], cl[3];
    if (lsq_fit(ux.data(), uy.data(), m, 2, cu, svd) != 0 || lsq_fit(lx.data(), ly.data(), m, 2, cl, svd) != 0)
        return -1;
    if (check) {
        float a = std::fabs(cl[2]), b = std::fabs(cu[2]);
        float mx = b > a ? b : a;  // Python max(a, b)
        if (mx > (float)0.05) return 1;
    }
    // _fit_points
    double mnu = ux[0], mxu = ux[0], mnl = lx[0], mxl = lx[0];
    for (int i = 0; i < m; i++) {
        if (ux[i] != ux[i] || lx[i] != lx[i] || uy[i] != uy[i] || ly[i] != ly[i]) return -1;
        mnu = std::min(mnu, ux[i]);
        mxu = std::max(mxu, ux[i]);
        mnl = std::min(mnl, lx[i]);
        mxl = std::max(mxl, lx[i]);
    }
    auto horner = [](const float* c, float x) { return ((c[2] * x + c[1]) * x) + c[0]; };
    float x0 = (float)mnu, x1 = (float)mxu, x2 = (float)mxl, x3 = (float)mnl;
    float P0[2] = {x0, horner(cu, x0)}, P1[2] = {x1, horner(cu, x1)};
    float P2[2] = {x2, horner(cl, x2)}, P3[2] = {x3, horner(cl, x3)};
    float h = hypf_np(P0[0], P0[1], P3[0], P3[1]), wd = hypf_np(P0[0], P0[1], P1[0], P1[1]);
    int kk = 0;
    if ((double)h > 1e-6) {
        float r = wd / h;
        if (!(std::fabs(r) < 2e9f)) return -1;  // int() of inf / NaN raises in Python
        kk = (int)r;
    }
    int n = std::min(std::max(kk, 0), 8) - 1;
    float top[16][2], bot[16][2];
    int np_ = 2;
    auto sample = [&](const float* c, const float* a, const float* b, float (*o)[2]) {
        float step = (b[0] - a[0]) / (float)n;
        o[0][0] = a[0];
        o[0][1] = a[1];
        for (int i = 1; i < n; i++) {
            float xs = (float)i * step + a[0];
            o[i][0] = xs;
            o[i][1] = ((c[2] * (xs * xs)) + (xs * c[1])) + c[0];
        }
        o[n][0] = b[0];
        o[n][1] = b[1];
    };
    if (n < 2) {
        top[0][0] = P0[0], top[0][1] = P0[1], top[1][0] = P1[0], top[1][1] = P1[1];
        bot[0][0] = P2[0], bot[0][1] = P2[1], bot[1][0] = P3[0], bot[1][1] = P3[1];
    } else {
        sample(cu, P0, P1, top);
        sample(cl, P2, P3, bot);
        np_ = n + 1;
    }
    // make_line: back to (x, y), clamp to the image
    float limx = (float)(W - 1), limy = (float)(H - 1);
    for (int i = 0; i < np_; i++) {
        float tx = top[i][0], ty = top[i][1], bx = bot[i][0], by = bot[i][1];
        if (vertical) {
            std::swap(tx, ty);
            std::swap(bx, by);
        }
        up_out[2 * i] = np_clipf(tx, 0.0f, limx);
        up_out[2 * i + 1] = np_clipf(ty, 0.0f, limy);
        lo_out[2 * i] = np_clipf(bx, 0.0f, limx);
        lo_out[2 * i + 1] = np_clipf(by, 0.0f, limy);
    }
    double bx0 = up_out[0], by0 = up_out[1], bx1 = bx0, by1 = by0;
    for (int i = 0; i < np_; i++)
        for (const float* p : {up_out + 2 * i, lo_out + 2 * i}) {
            double x = p[0], y = p[1];
            if (!std::isfinite(x) || !std::isfinite(y)) return -1;
            bx0 = std::min(bx0, x);
            bx1 = std::max(bx1, x);
            by0 = std::min(by0, y);
            by1 = std::max(by1, y);
        }
    box[0] = (i64)std::floor(bx0);
    box[1] = (i64)std::floor(by0);
    box[2] = (i64)std::ceil(bx1);
    box[3] = (i64)std::ceil(by1);
    float s = 0.0f;
    for (int i = 0; i < ncs; i++) s = s + cs[i];
    *score = s / (float)ncs;
    // _line_shape
    int M = 2 * np_;
    double PX[32], PY[32], t[32];
    for (int i = 0; i < np_; i++) {
        PX[i] = up_out[2 * i], PY[i] = up_out[2 * i + 1];
        PX[np_ + i] = lo_out[2 * i], PY[np_ + i] = lo_out[2 * i + 1];
    }
    for (int i = 0; i < M; i++) {
        int j = (i + 1) % M;
        t[i] = PX[i] * PY[j] - PX[j] * PY[i];
    }
    shape[0] = std::fabs(np_sum(t, M, 1)) / 2;
    double hh[16];
    for (int i = 0; i < np_; i++) {
        const float* l = lo_out + 2 * (np_ - 1 - i);
        double ax = up_out[2 * i], ay = up_out[2 * i + 1], lxv = l[0], lyv = l[1];
        ctr[2 * i] = (ax + lxv) / 2;
        ctr[2 * i + 1] = (ay + lyv) / 2;
        double dx = ax - lxv, dy = ay - lyv;
        hh[i] = std::sqrt((0.0 + dx * dx) + dy * dy);
    }
    shape[1] = np_sum(ctr, np_, 2) / np_;
    shape[2] = np_sum(ctr + 1, np_, 2) / np_;
    shape[3] = np_sum(hh, np_, 1) / np_;
    meta[0] = np_;
    meta[1] = n;
    return 0;
}

API int on_chain_line(const float* seg, int k, int vertical, int check, const float* cs, int ncs, int W, int H,
                      float* up_out, float* lo_out, int* meta, i64* box, float* score, double* shape, double* ctr) {
    return chain_line_impl(seg, k, vertical, check, cs, ncs, W, H, up_out, lo_out, meta, box, score, shape, ctr, false);
}

// The two calls above over a whole detector map at once (one call instead of one per component / chain; the same
// computations). on_seg_components: the ncomp components laid back to back, component c at cells starts[c] ..
// starts[c + 1]; its corners, chain indices and chain lengths go to det_out, chain_idx and chain_len at the same
// offsets, and nchains[c] = on_seg_component's return value (-1: the Python code decides that component).
API int on_seg_components(const float* det_in, const float* scores, const i64* flat, const i64* starts, int ncomp,
                          int hori, float xm, float ym, float thr, float* det_out, i64* chain_idx, i64* chain_len,
                          int* nchains) {
    for (int c = 0; c < ncomp; c++) {
        i64 a = starts[c];
        nchains[c] = on_seg_component(det_in + 8 * a, scores + a, flat + a, (int)(starts[c + 1] - a), hori, xm,
                                      ym, thr, det_out + 8 * a, chain_idx + a, chain_len + a);
    }
    return 0;
}

// on_chain_lines: chain j has the segments seg_off[j] .. seg_off[j + 1] of seg (4 corners each) and as many cell
// scores in cs; vertical[j]; the curve test when it has several segments. status[j] = on_chain_line's return value;
// its outputs at up / lo + 16 j (8 points), meta + 2 j, box + 4 j, score + j, shape + 4 j, ctr + 16 j.
API int on_chain_lines(const float* seg, const i64* seg_off, const int* vertical, const float* cs, int nch, int W, int H,
                       int* status, float* up, float* lo, int* meta, i64* box, float* score, double* shape, double* ctr) {
    for (int j = 0; j < nch; j++) {
        i64 a = seg_off[j];
        int k = (int)(seg_off[j + 1] - a);
        status[j] = on_chain_line(seg + 8 * a, k, vertical[j], k > 1, cs + a, k, W, H, up + 16 * (i64)j,
                                  lo + 16 * (i64)j, meta + 2 * (i64)j, box + 4 * (i64)j, score + j, shape + 4 * (i64)j,
                                  ctr + 16 * (i64)j);
    }
    return 0;
}

// _warp_coords + cv_warp_affine's map building: OpenCV 4.10 warpAffine fixed-point source coordinates
// (AB_BITS 10, 1/32 pixel) of every destination pixel -> int16 (x, y) and the uint16 sub-pixel table index.
// Returns -1 (use the Python path) when a coordinate is too large for the int64 steps.
API int on_warp_map(const double* M, int dw, int dh, short* xy, unsigned short* tab) {
    double D = M[0] * M[4] - M[1] * M[3];
    D = D != 0 ? 1.0 / D : 0.0;
    double a11 = M[4] * D, a22 = M[0] * D, a12 = -M[1] * D, a21 = -M[3] * D;
    double b1 = -a11 * M[2] - a12 * M[5];
    double b2 = -a21 * M[2] - a22 * M[5];
    const double scale = 1024.0, lim = 4.0e15;
    std::vector<i64> ad(dw), bd(dw);
    for (int x = 0; x < dw; x++) {
        double u = a11 * (double)x * scale, v = a21 * (double)x * scale;
        if (!(std::fabs(u) < lim) || !(std::fabs(v) < lim)) return -1;
        ad[x] = (i64)std::nearbyint(u);
        bd[x] = (i64)std::nearbyint(v);
    }
    for (int y = 0; y < dh; y++) {
        double u = (a12 * (double)y + b1) * scale, v = (a22 * (double)y + b2) * scale;
        if (!(std::fabs(u) < lim) || !(std::fabs(v) < lim)) return -1;
        i64 X0 = (i64)std::nearbyint(u) + 16, Y0 = (i64)std::nearbyint(v) + 16;
        short* o = xy + (i64)y * dw * 2;
        unsigned short* t = tab + (i64)y * dw;
        for (int x = 0; x < dw; x++) {
            i64 X = (X0 + ad[x]) >> 5, Y = (Y0 + bd[x]) >> 5;
            i64 xi = X >> 5, yi = Y >> 5;
            o[2 * x] = (short)(xi < -32768 ? -32768 : xi > 32767 ? 32767 : xi);
            o[2 * x + 1] = (short)(yi < -32768 ? -32768 : yi > 32767 ? 32767 : yi);
            t[x] = (unsigned short)(((Y & 31) * 32 + (X & 31)) & 0xffff);
        }
    }
    return 0;
}

API double on_np_sum(const double* a, i64 n, i64 s, int variant) {
    (void)variant;
    return np_sum(a, n, s);
}

// ------------------------------------------------------------------ ONNX Runtime through its C API
// The line models run here as well, so a whole line goes through without the Python GIL. The library is
// the onnxruntime.dll / .so of the Python onnxruntime package the engine uses (same build, same kernels,
// so the outputs are the same bits); sessions get the Python session options (ORT_ENABLE_ALL, sequential).
// OrtApi is a table of function pointers whose order never changes; only the entries below are used.
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <new>
#include <map>
#include <thread>
#include <unordered_map>
#ifdef ONEOCR_ORT_STATIC  // linked with ONNX Runtime (static builds, WebAssembly)
extern "C" const void* OrtGetApiBase();
#elif defined(_WINDOWS_)  // Lat engine: <windows.h> is already in; only the void* handle needs an overload
static inline void* GetProcAddress(void* module, const char* name) { return (void*)::GetProcAddress((HMODULE)module, name); }
#elif defined(_WIN32)  // the two loader calls, declared here instead of pulling in <windows.h>
extern "C" __declspec(dllimport) void* __stdcall LoadLibraryW(const wchar_t* name);
extern "C" __declspec(dllimport) void* __stdcall GetProcAddress(void* module, const char* name);
#else
#include <dlfcn.h>
#endif
#ifdef _WIN32
typedef wchar_t ortchar;  // ORTCHAR_T
#else
typedef char ortchar;
#endif

typedef void* OrtP;
typedef void* OrtSt;
struct OrtApiBaseT {
    const void* (*GetApi)(uint32_t version);
    const char* (*GetVersionString)();
};
enum {
    kCreateStatus = 0, kGetErrorCode = 1, kGetErrorMessage = 2, kCreateEnv = 3, kCreateSession = 7, kRun = 9,
    kCreateSessionOptions = 10, kSetSessionExecutionMode = 13, kDisableMemPattern = 17, kDisableCpuMemArena = 19,
    kSetSessionLogSeverityLevel = 22, kSetSessionGraphOptimizationLevel = 23,
    kSetIntraOpNumThreads = 24, kSetInterOpNumThreads = 25, kSessionGetInputCount = 30, kSessionGetOutputCount = 31,
    kSessionGetInputName = 36, kSessionGetOutputName = 37, kCreateTensorWithDataAsOrtValue = 49,
    kGetTensorMutableData = 51, kGetDimensionsCount = 61, kGetDimensions = 62, kGetTensorTypeAndShape = 65,
    kCreateCpuMemoryInfo = 69, kAllocatorFree = 76, kGetAllocatorWithDefaultOptions = 78, kReleaseStatus = 93,
    kReleaseMemoryInfo = 94, kReleaseSession = 95, kReleaseValue = 96, kReleaseTensorTypeAndShapeInfo = 99,
    kReleaseSessionOptions = 100, kAddSessionConfigEntry = 130, kRegisterAllocator = 176,
    kCreateEnvWithGlobalThreadPools = 119, kCreateThreadingOptions = 121, kReleaseThreadingOptions = 122,
    kSetGlobalIntraOpNumThreads = 147, kSetGlobalInterOpNumThreads = 148, kSetGlobalSpinControl = 149,
    kSessionOptionsAppendExecutionProvider = 216,
};
static void* const* g_ort = nullptr;
static OrtP g_env = nullptr, g_mem = nullptr, g_alloc = nullptr;
static std::mutex g_ort_mx;
static thread_local std::string g_ort_err;

template <class F>
static inline F ortf(int i) { return (F)g_ort[i]; }

static bool ort_ok(OrtSt s) {
    if (!s) return true;
    try {
        g_ort_err = ortf<const char* (*)(OrtSt)>(kGetErrorMessage)(s);
    } catch (...) {  // (no memory left even for the message)
        g_ort_err.clear();
    }
    ortf<void (*)(OrtSt)>(kReleaseStatus)(s);
    return false;
}

// Failures inside a page's line work: an ONNX Runtime run that returned an error (out of memory, most of all) or an
// exception caught around a line. Such a line is left unread (status < 1); the Python engine then reads it its own
// way, but the C++ engine (core/) has no other way: it asks on_page_failed after the page and fails the whole page
// (an error from oc_run) instead of returning it without those lines. The line work of a page runs on several
// threads: each installs the page's record for its duration (FailScope); ort_run and the exception handlers add to it.
struct PageFail {
    std::atomic<int> n{0};
    std::mutex mx;
    std::string msg;  // the first failure's message
};
static thread_local PageFail* g_tl_fail = nullptr;
static void page_fail(const char* msg) noexcept {
    PageFail* f = g_tl_fail;
    if (!f) return;
    if (f->n.fetch_add(1) != 0) return;
    try {
        std::lock_guard<std::mutex> lk(f->mx);
        f->msg = msg && *msg ? msg : "unknown error";
    } catch (...) {
    }
}
struct FailScope {
    PageFail* prev;
    explicit FailScope(PageFail* f) : prev(g_tl_fail) { g_tl_fail = f; }
    ~FailScope() { g_tl_fail = prev; }
};

struct OrtSess {
    OrtP s = nullptr;
    std::vector<std::string> in, out;
};
static std::vector<OrtSess*> g_sess;

API const char* on_ort_error() { return g_ort_err.c_str(); }

// ---- CPU allocator with a bounded cache, registered with the ONNX Runtime environment
// Without an arena (as oneocr.dll runs its sessions) every run takes its large buffers fresh from the OS, which
// costs a page fault per 4 KB on each run; with ORT's arena the memory of the biggest run so far stays held for
// good (GBs on dense pages). This allocator keeps freed blocks of 512 KB and more for reuse (smaller ones go to
// the C heap, which reuses them itself), and only during a phase (on_ort_phase): one detector run, whose maps are
// freed and asked for again within the run, and the reading of a page's lines, where the same models run
// hundreds of times; the cache is emptied when the phase ends, so the Python steps between and an idle engine
// hold what oneocr.dll's setup holds. In a phase it never lets what it holds (live + cached) rise above the most
// a plain allocator would have had live at once since the phase started, nor the cache above
// `cap`: a fresh block is allocated at the exact size asked, a cached one is reused only for a request at most 1/8
// smaller, and on a new high the cache gives back blocks (largest first). Results do not depend on it: blocks are
// aligned like ORT's own CPU allocator (64 bytes).
struct OrtAllocatorT {  // OrtAllocator as of version 17 (no Reserve / GetStats)
    uint32_t version;
    void* (*Alloc)(OrtAllocatorT*, size_t);
    void (*Free)(OrtAllocatorT*, void*);
    const void* (*Info)(const OrtAllocatorT*);
};
static std::mutex g_cache_mx;
static std::multimap<size_t, void*> g_cache_pool;  // block size -> block
static size_t g_cache_bytes = 0, g_cache_cap = 0;   // cached
static size_t g_live_req = 0, g_live_real = 0, g_live_high = 0;  // big blocks out: asked, held; the bound
static std::atomic<i64> g_cache_n{0}, g_cache_hit{0}, g_cache_big{0};
static bool g_cache_on = false, g_pattern = false, g_arena = false;
static int g_cache_phase = 0;  // phases running (under g_cache_mx)
static OrtAllocatorT g_cache_alloc;
static const size_t kHdr = 64, kBig = 512 * 1024;

#if defined(_MSC_VER)
#define ONEOCR_NOINLINE __declspec(noinline)
#else
#define ONEOCR_NOINLINE __attribute__((noinline))
#endif
static const size_t kOrtBlock = ~size_t(0);  // header mark of a block from ONNX Runtime's own allocator (cache_alloc_checked)
static void* cache_new(size_t c) { return ::operator new(c + kHdr, std::align_val_t(64)); }
static void cache_delete(void* b) { ::operator delete(b, std::align_val_t(64)); }
// Give back cached blocks, largest first, until live + cached <= the high mark (lock held).
static void cache_trim(std::vector<void*>& out) {
    while (!g_cache_pool.empty() && g_live_real + g_cache_bytes > g_live_high) {
        auto it = std::prev(g_cache_pool.end());
        g_cache_bytes -= it->first;
        out.push_back(it->second);
        g_cache_pool.erase(it);
    }
}
ONEOCR_NOINLINE static void* cache_alloc(OrtAllocatorT*, size_t n) {  // (not inlined: see cache_alloc_checked)
    size_t c = (n + 63) & ~size_t(63);
    void* b = nullptr;
    g_cache_n++;
    if (c >= kBig) {
        g_cache_big++;
        std::vector<void*> drop;
        {
            std::lock_guard<std::mutex> lk(g_cache_mx);
            auto it = g_cache_pool.lower_bound(c);
            if (it != g_cache_pool.end() && it->first <= c + c / 8) {
                b = it->second;
                c = it->first;
                g_cache_bytes -= c;
                g_cache_pool.erase(it);
                g_cache_hit++;
            }
            g_live_req += n;
            g_live_real += c;
            if (g_live_req > g_live_high) g_live_high = g_live_req;
            cache_trim(drop);
        }
        for (void* d : drop) cache_delete(d);
    }
    if (!b) {
        try {
            b = cache_new(c);
        } catch (...) {
            if (c >= kBig) {
                std::lock_guard<std::mutex> lk(g_cache_mx);
                g_live_req -= n, g_live_real -= c;
            }
            return nullptr;
        }
    }
    ((size_t*)b)[0] = c;
    ((size_t*)b)[1] = n;
    return (char*)b + kHdr;
}
static void cache_free(OrtAllocatorT*, void* p) {
    if (!p) return;
    void* b = (char*)p - kHdr;
    size_t c = ((size_t*)b)[0], n = ((size_t*)b)[1];
    if (c == kOrtBlock) {
        OrtAllocatorT* o = (OrtAllocatorT*)g_alloc;
        o->Free(o, b);
        return;
    }
    if (c >= kBig) {
        std::lock_guard<std::mutex> lk(g_cache_mx);
        g_live_req -= n;
        g_live_real -= c;
        if (g_cache_phase > 0 && g_cache_bytes + c <= g_cache_cap && g_live_real + g_cache_bytes + c <= g_live_high) {
            g_cache_pool.emplace(c, b);
            g_cache_bytes += c;
            return;
        }
    }
    cache_delete(b);
}
static const void* cache_info(const OrtAllocatorT*) { return g_mem; }

// (M5) ONNX Runtime does not check what a registered allocator returns: a null block is written to (a crash under
// memory pressure, research/port/M5_RELEASE.md 3.7). Its own CPU allocator throws std::bad_alloc, which it turns into
// an error status of the run. The registered allocator is therefore cache_alloc_checked: when cache_alloc cannot get a
// block it gives the cached blocks back and tries once more, then hands the request to ONNX Runtime's own CPU
// allocator (g_alloc, GetAllocatorWithDefaultOptions). That one either gives the block (marked kOrtBlock; cache_free
// hands it back to ONNX Runtime) or throws std::bad_alloc inside ONNX Runtime's own C++ runtime, where its run catches
// it. This code throws nothing, so it works the same with any C++ runtime on this side (MSVC's, the WebAssembly
// module's, zig's libc++ on Linux / macOS, which must never throw into ONNX Runtime's libstdc++ / libc++): the
// exception only unwinds through ort_block and cache_alloc_checked, which hold nothing to clean up (no landing pad, so
// no personality routine of this library runs; cache_alloc and cache_drop_all are kept out of line for that).
ONEOCR_NOINLINE static bool cache_drop_all() {
    std::vector<void*> drop;
    {
        std::lock_guard<std::mutex> lk(g_cache_mx);
        for (auto& kv : g_cache_pool) drop.push_back(kv.second);
        g_cache_pool.clear();
        g_cache_bytes = 0;
    }
    for (void* d : drop) cache_delete(d);
    return !drop.empty();
}
ONEOCR_NOINLINE static void* ort_block(size_t n) {
    OrtAllocatorT* o = (OrtAllocatorT*)g_alloc;
    char* b = (char*)o->Alloc(o, n + kHdr);  // throws std::bad_alloc (in ONNX Runtime) when it cannot
    if (!b) return nullptr;                  // (only for a size of 0, which never comes here)
    ((size_t*)b)[0] = kOrtBlock;
    ((size_t*)b)[1] = n;
    return b + kHdr;
}
static void* cache_alloc_checked(OrtAllocatorT* a, size_t n) {
#ifdef ONEOCR_TEST_ORT_BLOCK  // (test builds only: every other request goes to ONNX Runtime's allocator)
    static std::atomic<unsigned> k{0};
    if (k++ & 1) return ort_block(n);
#endif
    void* p = cache_alloc(a, n);
    if (p) return p;
    if (cache_drop_all() && (p = cache_alloc(a, n)) != nullptr) return p;
    return ort_block(n);
}

// The blocks a phase's end gives back are freed on a background thread: freeing tens of MB costs about a
// millisecond, which the caller would otherwise wait for. Without threads they are freed at once. (Never
// destroyed: the thread may outlive static destructors at exit.)
struct CacheReleaser {
    std::mutex m;
    std::condition_variable cv;
    std::vector<void*> q;
    bool started = false, ok = false;
};
static CacheReleaser* const g_rel = new CacheReleaser;
static void cache_release_loop() {
    std::vector<void*> v;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(g_rel->m);
            g_rel->cv.wait(lk, [] { return !g_rel->q.empty(); });
            v.swap(g_rel->q);
        }
        for (void* d : v) cache_delete(d);
        v.clear();
    }
}
static void cache_release(std::vector<void*>& drop) {
    if (drop.empty()) return;
    {
        std::lock_guard<std::mutex> lk(g_rel->m);
        if (!g_rel->started) {
            g_rel->started = true;
            try {
                std::thread(cache_release_loop).detach();
                g_rel->ok = true;
            } catch (...) {
            }
        }
        if (g_rel->ok) {
            g_rel->q.insert(g_rel->q.end(), drop.begin(), drop.end());
            g_rel->cv.notify_one();
            return;
        }
    }
    for (void* d : drop) cache_delete(d);
}

// A phase (a detector run, a page's line reading) starts (on != 0) or ends; when none is left running the cache
// is emptied (its blocks freed in the background, cache_release).
API void on_ort_phase(int on) {
    std::vector<void*> drop;
    {
        std::lock_guard<std::mutex> lk(g_cache_mx);
        if (on) {
            if (g_cache_phase++ == 0) g_live_high = g_live_req;  // the bound restarts with each phase
            return;
        }
        if (g_cache_phase > 0 && --g_cache_phase == 0) {
            for (auto& kv : g_cache_pool) drop.push_back(kv.second);
            g_cache_pool.clear();
            g_cache_bytes = 0;
        }
    }
    cache_release(drop);
}

// Allocator counters: out[0] calls, out[1] calls of 512 KB or more, out[2] of those served from the cache,
// out[3] bytes held in the cache, out[4] the bound on live + cached (blocks of 512 KB and more).
API void on_ort_cache_stats(i64* out) {
    out[0] = g_cache_n, out[1] = g_cache_big, out[2] = g_cache_hit;
    std::lock_guard<std::mutex> lk(g_cache_mx);
    out[3] = (i64)g_cache_bytes;
    out[4] = (i64)g_live_high;
}

// Register the caching allocator (cap in bytes) and give later sessions the environment's allocators; `flags`
// bit 0: keep ORT's memory pattern (one block per run), bit 1: keep ORT's own CPU memory arena in each session
// instead (holds the most a session ever needed: faster, more memory). Call before creating the sessions.
// Returns 0, or -1.
API int on_ort_cache(i64 cap, int flags) {
    std::lock_guard<std::mutex> lk(g_ort_mx);
    g_pattern = (flags & 1) != 0;
    g_arena = (flags & 2) != 0;
    if (!g_ort) {
        g_ort_err = "on_ort_init not called";
        return -1;
    }
    if (g_cache_on) {
        std::lock_guard<std::mutex> lc(g_cache_mx);
        g_cache_cap = (size_t)cap;
        return 0;
    }
    g_cache_cap = (size_t)cap;
    g_cache_alloc.version = 17;
    if (!g_alloc) {  // (no ONNX Runtime allocator to fall back on: ONNX Runtime keeps its own)
        g_ort_err = "no default allocator";
        return -1;
    }
    g_cache_alloc.Alloc = cache_alloc_checked;
    g_cache_alloc.Free = cache_free;
    g_cache_alloc.Info = cache_info;
    if (!ort_ok(ortf<OrtSt (*)(OrtP, OrtAllocatorT*)>(kRegisterAllocator)(g_env, &g_cache_alloc))) return -1;
    g_cache_on = true;
    return 0;
}

#if defined(__EMSCRIPTEN_PTHREADS__)
static int g_ort_global_threads = 0;  // (WebAssembly with threads) the environment's intra-op pool, see on_ort_init
API void on_ort_global_threads(int n) { g_ort_global_threads = n; }
#endif
// Load the ONNX Runtime shared library at `path` (ignored when linked statically) and create the environment.
// Returns 0, or -1 (see on_ort_error).
API int on_ort_init(const ortchar* path) {
    std::lock_guard<std::mutex> lk(g_ort_mx);
    if (g_ort) return 0;
    const OrtApiBaseT* (*base)() = nullptr;
#ifdef ONEOCR_ORT_STATIC
    (void)path;
    base = (const OrtApiBaseT* (*)())OrtGetApiBase;
#elif defined(_WIN32)
    void* h = LoadLibraryW(path);  // the onnxruntime module has it loaded already: same handle
    if (h) base = (const OrtApiBaseT* (*)())GetProcAddress(h, "OrtGetApiBase");
#else
    void* h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (h) base = (const OrtApiBaseT* (*)())dlsym(h, "OrtGetApiBase");
#endif
    if (!base) {
        g_ort_err = "cannot load ONNX Runtime (OrtGetApiBase)";
        return -1;
    }
    void* const* api = (void* const*)base()->GetApi(17);
    if (!api) {
        g_ort_err = "OrtApi 17 not available";
        return -1;
    }
    g_ort = api;
    // the table must answer like the C API: a status made with a message gives that message back
    OrtSt t = ortf<OrtSt (*)(int, const char*)>(kCreateStatus)(2, "oneocr-probe");
    bool same = t && std::string(ortf<const char* (*)(OrtSt)>(kGetErrorMessage)(t)) == "oneocr-probe" &&
                ortf<int (*)(OrtSt)>(kGetErrorCode)(t) == 2;
    if (t) ortf<void (*)(OrtSt)>(kReleaseStatus)(t);
    if (!same) {
        g_ort = nullptr;
        g_ort_err = "unexpected OrtApi layout";
        return -1;
    }
#if defined(__EMSCRIPTEN_PTHREADS__)
    // ONNX Runtime's WebAssembly build with threads makes sessions use the environment's thread pools (its
    // SessionOptions default, to keep the number of Web Workers down), so the environment is made with them:
    // intra-op g_ort_global_threads threads (0: ONNX Runtime's default), no spinning (as allow_spinning 0).
    OrtP tp = nullptr;
    bool env_ok = ort_ok(ortf<OrtSt (*)(OrtP*)>(kCreateThreadingOptions)(&tp)) &&
                  ort_ok(ortf<OrtSt (*)(OrtP, int)>(kSetGlobalIntraOpNumThreads)(tp, g_ort_global_threads)) &&
                  ort_ok(ortf<OrtSt (*)(OrtP, int)>(kSetGlobalInterOpNumThreads)(tp, 1)) &&
                  ort_ok(ortf<OrtSt (*)(OrtP, int)>(kSetGlobalSpinControl)(tp, 0)) &&
                  ort_ok(ortf<OrtSt (*)(int, const char*, OrtP, OrtP*)>(kCreateEnvWithGlobalThreadPools)(
                      3, "oneocr", tp, &g_env));
    if (tp) ortf<void (*)(OrtP)>(kReleaseThreadingOptions)(tp);
#else
    bool env_ok = ort_ok(ortf<OrtSt (*)(int, const char*, OrtP*)>(kCreateEnv)(3, "oneocr", &g_env));
#endif
    if (!env_ok || !ort_ok(ortf<OrtSt (*)(int, int, OrtP*)>(kCreateCpuMemoryInfo)(0, 0, &g_mem)) ||
        !ort_ok(ortf<OrtSt (*)(OrtP*)>(kGetAllocatorWithDefaultOptions)(&g_alloc))) {
        g_ort = nullptr;
        return -1;
    }
    return 0;
}

// (port M4) The model roles whose sessions get ONNX Runtime's WebGPU execution provider: bit r for role r
// (kRole*). Always 0 unless the build has ONEOCR_WEBGPU (the WebAssembly + WebGPU build, research/port/M4_WEBGPU.md);
// it applies to the sessions made after it is set (they are made on first use).
enum { kRoleDet = 0, kRoleCls = 1, kRoleRec = 2, kRoleRej = 3, kRoleConf = 4, kRoleLay = 5, kRoleCount = 6 };
static std::atomic<int> g_webgpu{0};

// Session for a model file with `threads` intra-op threads (0: ONNX Runtime's default), for model role `role` (kRole*,
// -1: none). Returns its id or -1.
static int ort_session(const ortchar* path, int threads, int role) {
    std::lock_guard<std::mutex> lk(g_ort_mx);
    if (!g_ort) {
        g_ort_err = "on_ort_init not called";
        return -1;
    }
    OrtP so = nullptr;
    if (!ort_ok(ortf<OrtSt (*)(OrtP*)>(kCreateSessionOptions)(&so))) return -1;
    // the options oneocr.dll gives every session (read off its OrtApi calls): sequential, ORT_ENABLE_ALL, no CPU
    // memory arena and no memory pattern (each run's buffers are freed after it), no spinning; the buffers come
    // from the caching allocator (on_ort_cache) unless the arena is kept
    auto cfg = [&](const char* k, const char* v) {
        return ort_ok(ortf<OrtSt (*)(OrtP, const char*, const char*)>(kAddSessionConfigEntry)(so, k, v));
    };
    bool ok = ort_ok(ortf<OrtSt (*)(OrtP, int)>(kSetSessionLogSeverityLevel)(so, 3)) &&
              ort_ok(ortf<OrtSt (*)(OrtP, int)>(kSetSessionExecutionMode)(so, 0)) &&
              (g_arena || ort_ok(ortf<OrtSt (*)(OrtP)>(kDisableCpuMemArena)(so))) &&
              cfg("session.use_env_allocators", g_cache_on && !g_arena ? "1" : "0") &&
              (g_pattern || ort_ok(ortf<OrtSt (*)(OrtP)>(kDisableMemPattern)(so))) &&
              ort_ok(ortf<OrtSt (*)(OrtP, int)>(kSetSessionGraphOptimizationLevel)(so, 99)) &&
              ort_ok(ortf<OrtSt (*)(OrtP, int)>(kSetIntraOpNumThreads)(so, threads)) &&
              cfg("session.disable_quant_qdq", "0") && cfg("session.intra_op.allow_spinning", "0");
#ifdef ONEOCR_WEBGPU
    // the nodes the WebGPU EP has no kernel for stay on the CPU EP (ONNX Runtime inserts the copies between them)
    if (ok && role >= 0 && (g_webgpu.load() >> role & 1))
        ok = ort_ok(ortf<OrtSt (*)(OrtP, const char*, const char* const*, const char* const*, size_t)>(
            kSessionOptionsAppendExecutionProvider)(so, "WebGPU", nullptr, nullptr, 0));
#else
    (void)role;
#endif
    auto* S = new OrtSess();
    ok = ok && ort_ok(ortf<OrtSt (*)(OrtP, const ortchar*, OrtP, OrtP*)>(kCreateSession)(g_env, path, so, &S->s));
    ortf<void (*)(OrtP)>(kReleaseSessionOptions)(so);
    size_t ni = 0, no = 0;
    ok = ok && ort_ok(ortf<OrtSt (*)(OrtP, size_t*)>(kSessionGetInputCount)(S->s, &ni)) &&
         ort_ok(ortf<OrtSt (*)(OrtP, size_t*)>(kSessionGetOutputCount)(S->s, &no));
    for (int io = 0; ok && io < 2; io++)
        for (size_t i = 0; ok && i < (io ? no : ni); i++) {
            char* nm = nullptr;
            ok = ort_ok(ortf<OrtSt (*)(OrtP, size_t, OrtP, char**)>(io ? kSessionGetOutputName : kSessionGetInputName)(
                S->s, i, g_alloc, &nm));
            if (ok) {
                (io ? S->out : S->in).push_back(nm);
                ortf<OrtSt (*)(OrtP, void*)>(kAllocatorFree)(g_alloc, nm);
            }
        }
    if (!ok) {
        if (S->s) ortf<void (*)(OrtP)>(kReleaseSession)(S->s);
        delete S;
        return -1;
    }
    g_sess.push_back(S);
    return (int)g_sess.size() - 1;
}
API int on_ort_session(const ortchar* path, int threads) { return ort_session(path, threads, -1); }

static OrtSess* ort_sess(int id) {
    std::lock_guard<std::mutex> lk(g_ort_mx);
    return id >= 0 && id < (int)g_sess.size() ? g_sess[id] : nullptr;
}

// Release session `id` and its model memory (oc_destroy). Its slot stays empty: ids are never reused, so an id
// that is still held somewhere finds no session (ort_sess: nullptr) instead of another model's. Never while that
// session runs (a handle is not destroyed during its own oc_run).
static void ort_session_free(int id) {
    OrtSess* S = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_ort_mx);
        if (id < 0 || id >= (int)g_sess.size()) return;
        S = g_sess[id];
        g_sess[id] = nullptr;
    }
    if (!S) return;
    if (S->s) ortf<void (*)(OrtP)>(kReleaseSession)(S->s);
    delete S;
}
API void on_ort_session_free(int id) { ort_session_free(id); }

struct OrtIn {
    const char* name;
    void* data;
    size_t bytes;
    std::vector<i64> shape;
    int type;  // 1 float, 6 int32
};
// A float32 output: copied into v, or (ort_run with keep) left in ONNX Runtime's own buffer, which the OrtOutT
// owns until it is reset or destroyed (p, n).
struct OrtOutT {
    std::vector<float> v;
    std::vector<i64> shape;
    OrtP val = nullptr;
    float* p = nullptr;
    size_t n = 0;
    OrtOutT() = default;
    OrtOutT(const OrtOutT&) = delete;
    OrtOutT& operator=(const OrtOutT&) = delete;
    OrtOutT(OrtOutT&& o) noexcept : v(std::move(o.v)), shape(std::move(o.shape)), val(o.val), p(o.p), n(o.n) {
        o.val = nullptr, o.p = nullptr, o.n = 0;
    }
    OrtOutT& operator=(OrtOutT&& o) noexcept {
        if (this != &o) {
            reset();
            v = std::move(o.v), shape = std::move(o.shape), val = o.val, p = o.p, n = o.n;
            o.val = nullptr, o.p = nullptr, o.n = 0;
        }
        return *this;
    }
    ~OrtOutT() { reset(); }
    void reset() {
        if (val) ortf<void (*)(OrtP)>(kReleaseValue)(val);
        val = nullptr, p = nullptr, n = 0;
        std::vector<float>().swap(v);
    }
};

// Run a session: all its outputs (float32) in session order; output `keep` (if >= 0) is not copied but kept in
// ONNX Runtime's buffer (OrtOutT::p, n), as oneocr.dll reads it. Returns false on an error (on_ort_error).
static bool ort_run(OrtSess* S, const std::vector<OrtIn>& ins, std::vector<OrtOutT>& outs, int keep = -1) {
    std::vector<OrtP> iv(ins.size(), nullptr), ov(S->out.size(), nullptr);
    std::vector<const char*> inames, onames;
    bool ok = true;
    for (size_t i = 0; ok && i < ins.size(); i++) {
        inames.push_back(ins[i].name);
        ok = ort_ok(ortf<OrtSt (*)(OrtP, void*, size_t, const i64*, size_t, int, OrtP*)>(kCreateTensorWithDataAsOrtValue)(
            g_mem, ins[i].data, ins[i].bytes, ins[i].shape.data(), ins[i].shape.size(), ins[i].type, &iv[i]));
    }
    for (auto& n : S->out) onames.push_back(n.c_str());
    if (ok)
        ok = ort_ok(ortf<OrtSt (*)(OrtP, OrtP, const char* const*, const OrtP*, size_t, const char* const*, size_t, OrtP*)>(
            kRun)(S->s, nullptr, inames.data(), iv.data(), iv.size(), onames.data(), onames.size(), ov.data()));
    outs.clear();
    outs.resize(ov.size());
    for (size_t i = 0; ok && i < ov.size(); i++) {
        OrtP info = nullptr;
        size_t nd = 0;
        float* p = nullptr;
        ok = ort_ok(ortf<OrtSt (*)(OrtP, OrtP*)>(kGetTensorTypeAndShape)(ov[i], &info));
        ok = ok && ort_ok(ortf<OrtSt (*)(OrtP, size_t*)>(kGetDimensionsCount)(info, &nd));
        if (ok) {
            outs[i].shape.resize(nd);
            ok = ort_ok(ortf<OrtSt (*)(OrtP, i64*, size_t)>(kGetDimensions)(info, outs[i].shape.data(), nd));
        }
        if (info) ortf<void (*)(OrtP)>(kReleaseTensorTypeAndShapeInfo)(info);
        ok = ok && ort_ok(ortf<OrtSt (*)(OrtP, void**)>(kGetTensorMutableData)(ov[i], (void**)&p));
        if (ok) {
            i64 n = 1;
            for (i64 d : outs[i].shape) n *= d;
            if ((int)i == keep) {
                outs[i].val = ov[i], outs[i].p = p, outs[i].n = (size_t)n;
                ov[i] = nullptr;
            } else {
                outs[i].v.assign(p, p + n);
            }
        }
    }
    for (OrtP v : iv)
        if (v) ortf<void (*)(OrtP)>(kReleaseValue)(v);
    for (OrtP v : ov)
        if (v) ortf<void (*)(OrtP)>(kReleaseValue)(v);
    if (!ok) page_fail(g_ort_err.c_str());
    return ok;
}

// Run session `sid` on float32 inputs (names[i], data[i], ndims[i] dims taken in turn from shapes). Every output
// (float32) is written back to back into out (cap floats); dims gets, per output, its ndim then 8 dim slots.
// Returns the number of floats written, -2 when cap is too small, -1 on an error (see on_ort_error).
API i64 on_ort_run(int sid, int nin, const char* const* names, const float* const* data, const i64* shapes,
                   const int* ndims, float* out, i64 cap, i64* dims) {
    OrtSess* S = ort_sess(sid);
    if (!S) return -1;
    std::vector<OrtP> iv(nin, nullptr), ov(S->out.size(), nullptr);
    std::vector<const char*> onames;
    for (auto& nm : S->out) onames.push_back(nm.c_str());
    bool ok = true;
    const i64* sh = shapes;
    for (int i = 0; ok && i < nin; i++) {
        i64 n = 1;
        for (int d = 0; d < ndims[i]; d++) n *= sh[d];
        ok = ort_ok(ortf<OrtSt (*)(OrtP, void*, size_t, const i64*, size_t, int, OrtP*)>(kCreateTensorWithDataAsOrtValue)(
            g_mem, (void*)data[i], (size_t)n * 4, sh, (size_t)ndims[i], 1, &iv[i]));
        sh += ndims[i];
    }
    if (ok)
        ok = ort_ok(ortf<OrtSt (*)(OrtP, OrtP, const char* const*, const OrtP*, size_t, const char* const*, size_t, OrtP*)>(
            kRun)(S->s, nullptr, names, iv.data(), iv.size(), onames.data(), onames.size(), ov.data()));
    i64 at = 0;
    for (size_t i = 0; ok && i < ov.size(); i++) {
        OrtP info = nullptr;
        size_t nd = 0;
        float* p = nullptr;
        i64 shp[8] = {0};
        ok = ort_ok(ortf<OrtSt (*)(OrtP, OrtP*)>(kGetTensorTypeAndShape)(ov[i], &info));
        ok = ok && ort_ok(ortf<OrtSt (*)(OrtP, size_t*)>(kGetDimensionsCount)(info, &nd)) && nd <= 8;
        ok = ok && ort_ok(ortf<OrtSt (*)(OrtP, i64*, size_t)>(kGetDimensions)(info, shp, nd));
        if (info) ortf<void (*)(OrtP)>(kReleaseTensorTypeAndShapeInfo)(info);
        ok = ok && ort_ok(ortf<OrtSt (*)(OrtP, void**)>(kGetTensorMutableData)(ov[i], (void**)&p));
        if (!ok) break;
        i64 n = 1;
        for (size_t d = 0; d < nd; d++) n *= shp[d];
        if (at + n > cap) {
            at = -2;
            break;
        }
        std::copy(p, p + n, out + at);
        at += n;
        dims[9 * i] = (i64)nd;
        for (size_t d = 0; d < 8; d++) dims[9 * i + 1 + d] = shp[d];
    }
    for (OrtP v : iv)
        if (v) ortf<void (*)(OrtP)>(kReleaseValue)(v);
    for (OrtP v : ov)
        if (v) ortf<void (*)(OrtP)>(kReleaseValue)(v);
    return ok ? at : -1;
}

// Name of output (io = 1) or input (io = 0) i of session sid, or null.
API const char* on_ort_name(int sid, int io, int i) {
    OrtSess* S = ort_sess(sid);
    if (!S) return nullptr;
    const auto& v = io ? S->out : S->in;
    return i >= 0 && i < (int)v.size() ? v[i].c_str() : nullptr;
}

// Test entry: run a line model on x (1 x C x H x W float32; seq >= 0 adds seq_lengths = [seq]). All outputs
// are written back to back into out; dims gets, per output, ndim then its dims (up to 4). Returns the number
// of floats written, or -1.
API i64 on_ort_test(int sid, const float* x, const i64* shape, int ndim, int seq, float* out, i64 cap, i64* dims) {
    OrtSess* S = ort_sess(sid);
    if (!S) return -1;
    i64 n = 1;
    for (int i = 0; i < ndim; i++) n *= shape[i];
    int32_t sl = seq;
    std::vector<OrtIn> ins = {{"data", (void*)x, (size_t)n * 4, std::vector<i64>(shape, shape + ndim), 1}};
    if (seq >= 0) ins.push_back({"seq_lengths", &sl, 4, {1}, 6});
    std::vector<OrtOutT> outs;
    if (!ort_run(S, ins, outs)) return -1;
    i64 w = 0;
    for (size_t i = 0; i < outs.size(); i++) {
        dims[5 * i] = (i64)outs[i].shape.size();
        for (size_t k = 0; k < outs[i].shape.size() && k < 4; k++) dims[5 * i + 1 + k] = outs[i].shape[k];
        if (w + (i64)outs[i].v.size() > cap) return -1;
        std::copy(outs[i].v.begin(), outs[i].v.end(), out + w);
        w += (i64)outs[i].v.size();
    }
    return w;
}

// ------------------------------------------------------------------ OpenCV 8-bit image operations
// The generic (non-IPP) OpenCV code paths the engine relies on, integer for integer: resize INTER_LINEAR,
// remap INTER_LINEAR with a constant border, RGB -> gray, adaptiveThreshold (mean), Jacobi eigen (2 x 2).
static inline int cv_floorf(float v) {
    int i = (int)v;
    return i - (i > v);
}
static inline int cv_roundf(float v) {
#if defined(_M_X64) || defined(__x86_64__)
    return _mm_cvtss_si32(_mm_set_ss(v));
#else
    return (int)std::nearbyintf(v);
#endif
}
static inline short sat_s16(int v) { return (short)(v < -32768 ? -32768 : v > 32767 ? 32767 : v); }
static inline u8 sat_u8(int v) { return (u8)(v < 0 ? 0 : v > 255 ? 255 : v); }

// cv::resize(src, dst, (dw, dh), interpolation=INTER_LINEAR) for 8-bit images with cn channels.
static void cv_resize_u8(const u8* src, int sw, int sh, int cn, u8* dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        std::memcpy(dst, src, (size_t)sw * sh * cn);
        return;
    }
    double inv_x = (double)dw / sw, inv_y = (double)dh / sh;
    double scale_x = 1. / inv_x, scale_y = 1. / inv_y;
    int isx = cv_round(scale_x), isy = cv_round(scale_y);
    bool area_fast = std::fabs(scale_x - isx) < DBL_EPSILON && std::fabs(scale_y - isy) < DBL_EPSILON;
    if (area_fast && isx == 2 && isy == 2) {  // INTER_AREA fast path, (a + b + c + d + 2) >> 2
        for (int y = 0; y < dh; y++) {
            const u8* r0 = src + (size_t)(2 * y) * sw * cn;
            const u8* r1 = r0 + (size_t)sw * cn;
            u8* d = dst + (size_t)y * dw * cn;
            for (int x = 0; x < dw; x++)
                for (int k = 0; k < cn; k++) {
                    int a = 2 * x * cn + k;
                    d[x * cn + k] = (u8)((r0[a] + r0[a + cn] + r1[a] + r1[a + cn] + 2) >> 2);
                }
        }
        return;
    }
    int W = dw * cn, xmax = dw;
    std::vector<int> xofs(W);
    std::vector<short> ialpha(2 * W);
    for (int dx = 0; dx < dw; dx++) {
        float fx = (float)((dx + 0.5) * scale_x - 0.5);
        int sx = cv_floorf(fx);
        fx -= sx;
        if (sx < 0) fx = 0, sx = 0;
        if (sx + 1 >= sw) {
            xmax = std::min(xmax, dx);
            if (sx >= sw - 1) fx = 0, sx = sw - 1;
        }
        short a0 = sat_s16(cv_roundf((1.f - fx) * 2048.f)), a1 = sat_s16(cv_roundf(fx * 2048.f));
        for (int k = 0; k < cn; k++) {
            xofs[dx * cn + k] = sx * cn + k;
            ialpha[(dx * cn + k) * 2] = a0;
            ialpha[(dx * cn + k) * 2 + 1] = a1;
        }
    }
    xmax *= cn;
    std::vector<int> r0(W), r1(W);
    int p0 = -1, p1 = -1;
    auto hrow = [&](int y, int* D) {
        const u8* S = src + (size_t)y * sw * cn;
        int dx = 0;
        for (; dx < xmax; dx++) {
            int sx = xofs[dx];
            D[dx] = S[sx] * ialpha[2 * dx] + S[sx + cn] * ialpha[2 * dx + 1];
        }
        for (; dx < W; dx++) D[dx] = S[xofs[dx]] * 2048;
    };
    for (int dy = 0; dy < dh; dy++) {
        float fy = (float)((dy + 0.5) * scale_y - 0.5);
        int sy = cv_floorf(fy);
        fy -= sy;
        short b0 = sat_s16(cv_roundf((1.f - fy) * 2048.f)), b1 = sat_s16(cv_roundf(fy * 2048.f));
        int y0 = std::min(std::max(sy, 0), sh - 1), y1 = std::min(std::max(sy + 1, 0), sh - 1);
        if (y0 == p1) {
            std::swap(r0, r1);
            std::swap(p0, p1);
        }
        if (y0 != p0) hrow(y0, r0.data()), p0 = y0;
        if (y1 != p1) {
            if (y1 == p0)
                r1 = r0;
            else
                hrow(y1, r1.data());
            p1 = y1;
        }
        u8* d = dst + (size_t)dy * W;
        for (int x = 0; x < W; x++)
            d[x] = sat_u8((((b0 * (r0[x] >> 4)) >> 16) + ((b1 * (r1[x] >> 4)) >> 16) + 2) >> 2);
    }
}

// cv::remap(src, xy (CV_16SC2), tab (CV_16UC1), INTER_LINEAR, BORDER_CONSTANT, cval) for 8-bit images.
static void cv_remap_u8(const u8* src, int sw, int sh, int cn, const short* xy, const unsigned short* tab, int dw,
                        int dh, const u8* cval, u8* dst) {
    for (int y = 0; y < dh; y++)
        for (int x = 0; x < dw; x++) {
            i64 i = (i64)y * dw + x;
            int sx = xy[2 * i], sy = xy[2 * i + 1], a = tab[i];
            int fx = a & 31, fy = a >> 5;
            int w0 = (32 - fy) * (32 - fx) * 32, w1 = (32 - fy) * fx * 32, w2 = fy * (32 - fx) * 32, w3 = fy * fx * 32;
            u8* D = dst + i * cn;
            if (sx >= sw || sx + 1 < 0 || sy >= sh || sy + 1 < 0) {
                for (int k = 0; k < cn; k++) D[k] = cval[k];
                continue;
            }
            bool x0 = sx >= 0, x1 = sx + 1 < sw, y0 = sy >= 0, y1 = sy + 1 < sh;
            const u8* S = src + ((i64)sy * sw + sx) * cn;
            for (int k = 0; k < cn; k++) {
                int v0 = x0 && y0 ? S[k] : cval[k];
                int v1 = x1 && y0 ? S[cn + k] : cval[k];
                int v2 = x0 && y1 ? S[(i64)sw * cn + k] : cval[k];
                int v3 = x1 && y1 ? S[(i64)sw * cn + cn + k] : cval[k];
                D[k] = sat_u8((v0 * w0 + v1 * w1 + v2 * w2 + v3 * w3 + (1 << 14)) >> 15);
            }
        }
}

// cv::cvtColor(rgb, COLOR_RGB2GRAY) for 8-bit: (9798 R + 19235 G + 3735 B + 16384) >> 15
static void cv_rgb2gray(const u8* src, i64 n, u8* dst) {
    for (i64 i = 0; i < n; i++)
        dst[i] = (u8)((src[3 * i] * 9798 + src[3 * i + 1] * 19235 + src[3 * i + 2] * 3735 + 16384) >> 15);
}

// cv::adaptiveThreshold(gray, 255, ADAPTIVE_THRESH_MEAN_C, THRESH_BINARY_INV, block, delta): 255 where
// gray - mean <= -floor(delta); mean = the block's average (replicated border) rounded to nearest.
static void cv_adaptive_mean_inv(const u8* g, int w, int h, int block, double delta, u8* out) {
    int r = block / 2, idelta = (int)std::floor(delta);
    double scale = 1. / ((double)block * block);
    std::vector<int> col((size_t)w * h);  // column sums over the rows window
    std::vector<int> cs(w, 0);
    for (int y = 0; y < h; y++) {
        if (y == 0) {
            for (int x = 0; x < w; x++) {
                int s = 0;
                for (int k = -r; k <= r; k++) s += g[(i64)std::min(std::max(k, 0), h - 1) * w + x];
                cs[x] = s;
            }
        } else {
            int ya = std::min(std::max(y - r - 1, 0), h - 1), yb = std::min(std::max(y + r, 0), h - 1);
            for (int x = 0; x < w; x++) cs[x] += g[(i64)yb * w + x] - g[(i64)ya * w + x];
        }
        int s = 0;
        for (int k = -r; k <= r; k++) s += cs[std::min(std::max(k, 0), w - 1)];
        for (int x = 0; x < w; x++) {
            if (x > 0) s += cs[std::min(x + r, w - 1)] - cs[std::max(x - r - 1, 0)];
            int mean = sat_u8(cv_round(s * scale));
            out[(i64)y * w + x] = (int)g[(i64)y * w + x] - mean <= -idelta ? 255 : 0;
        }
    }
}

// hypot as OpenCV's lapack.cpp defines it (not libm's): the larger magnitude times sqrt(1 + ratio^2).
static double cv_hypot(double a, double b) {
    a = std::fabs(a);
    b = std::fabs(b);
    if (a > b) {
        b /= a;
        return a * std::sqrt(1 + b * b);
    }
    if (b > 0) {
        a /= b;
        return b * std::sqrt(1 + a * a);
    }
    return 0;
}

// cv::eigen of a symmetric 2 x 2 float64 matrix (hal::Jacobi): eigenvalues descending, eigenvectors as rows.
static void cv_eigen2(const double A_[4], double W[2], double V[4]) {
    double A[4] = {A_[0], A_[1], A_[2], A_[3]};
    const double eps = DBL_EPSILON;
    V[0] = 1, V[1] = 0, V[2] = 0, V[3] = 1;
    W[0] = A[0], W[1] = A[3];
    for (int it = 0; it < 120; it++) {
        double p = A[1];
        if (std::fabs(p) <= eps) break;
        double y = (W[1] - W[0]) * 0.5;
        double t = std::fabs(y) + cv_hypot(p, y);
        double s = cv_hypot(p, t);
        double c = t / s;
        s = p / s;
        t = (p / t) * p;
        if (y < 0) s = -s, t = -t;
        A[1] = 0;
        W[0] -= t;
        W[1] += t;
        for (int i = 0; i < 2; i++) {
            double a0 = V[i], b0 = V[2 + i];
            V[i] = a0 * c - b0 * s;
            V[2 + i] = a0 * s + b0 * c;
        }
    }
    if (W[0] < W[1]) {
        std::swap(W[0], W[1]);
        std::swap(V[0], V[2]);
        std::swap(V[1], V[3]);
    }
}

// test entries
API void on_cv_resize(const u8* src, int sw, int sh, int cn, u8* dst, int dw, int dh) { cv_resize_u8(src, sw, sh, cn, dst, dw, dh); }
API void on_cv_remap(const u8* src, int sw, int sh, int cn, const short* xy, const unsigned short* tab, int dw, int dh,
                     const u8* cval, u8* dst) { cv_remap_u8(src, sw, sh, cn, xy, tab, dw, dh, cval, dst); }
API void on_cv_gray_thr(const u8* rgb, int w, int h, u8* gray, u8* bw) {
    cv_rgb2gray(rgb, (i64)w * h, gray);
    cv_adaptive_mean_inv(gray, w, h, 61, 10.0, bw);
}
API void on_cv_eigen2(const double* A, double* W, double* V) { cv_eigen2(A, W, V); }

// ================================================================== native line pipeline
// The per-line part of OneOCR._run -- crop_line, classify, read_line, line_accepted, line_result -- for all lines
// of a page, on standard C++ threads. Each step is the Python reference's, built from the ports above (rectify,
// OpenCV 8-bit operations, lattice, n-best, features, ONNX Runtime). The page-level decisions between the steps
// (flip votes, script fallback, page layout, Unicode text, bidi, Thai word breaks) stay in Python. A line that
// some step cannot take (status < 0) goes through the Python code, which gives the same result.
#include <atomic>
#include <functional>
#include <memory>
#include <condition_variable>
#include <thread>

// Optional per-step timing (on_prof): thread time summed per pipeline step, only while enabled.
#include <chrono>
static std::atomic<bool> g_prof_on(false);
static std::atomic<i64> g_prof[16];
struct ProfT {
    int k;
    std::chrono::steady_clock::time_point t0;
    explicit ProfT(int key) : k(key) {
        if (g_prof_on.load(std::memory_order_relaxed)) t0 = std::chrono::steady_clock::now();
    }
    ~ProfT() {
        if (g_prof_on.load(std::memory_order_relaxed))
            g_prof[k] += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    }
};
// on: 1 enable and reset, 0 disable; out (16 int64): nanoseconds per step
API void on_prof(int on, i64* out) {
    if (out)
        for (int i = 0; i < 16; i++) out[i] = g_prof[i].load();
    if (on)
        for (int i = 0; i < 16; i++) g_prof[i] = 0;
    g_prof_on = on != 0;
}

#if defined(__EMSCRIPTEN_PTHREADS__) || defined(LAT_ENGINE)
// (Lat: a page has more and shorter stages than in the original, and starting 11 threads for each costs up to 1 ms.)
// WebAssembly with threads: a thread is a Web Worker, and a finished thread's Worker (and its stack) goes back to
// Emscripten's pool only when the thread that made it returns to its event loop, which never happens during an OCR
// call. Threads made per call (par_for, on_page_free below) therefore pile up: in a loop over 150 images the
// module's memory grew 7 MB and the process 20 MB an image. Instead a fixed set of helper threads, made when first
// needed and reused by every call. One job at a time: a call made while the helpers are busy (from a helper, or
// from another thread) runs on its caller alone.
struct HelperPool {
    std::mutex m;
    std::condition_variable go, done;
    int nthreads = 0;                              // helpers made so far
    const std::function<void()>* job = nullptr;    // current job, valid while want > 0 or running > 0
    int want = 0, running = 0;
    unsigned gen = 0;
    bool busy = false;

    void loop() {
        unsigned seen = 0;
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
            go.wait(lk, [&] { return gen != seen && want > 0; });
            seen = gen;
            want--;
            running++;
            const std::function<void()>* f = job;
            lk.unlock();
            (*f)();
            lk.lock();
            running--;
            if (running == 0 && want == 0) done.notify_all();
        }
    }
    // f on the caller and up to `helpers` helper threads; false (nothing run) when the pool is busy
    bool run(int helpers, const std::function<void()>& f) {
        {
            std::lock_guard<std::mutex> lk(m);
            if (busy) return false;
            busy = true;
            while (nthreads < helpers) {
                try {
                    std::thread([this] { loop(); }).detach();
                    nthreads++;
                } catch (...) {
                    break;
                }
            }
            job = &f;
            want = std::min(helpers, nthreads);
            gen++;
        }
        go.notify_all();
        f();
        std::unique_lock<std::mutex> lk(m);
        want = 0;  // helpers that have not started this job do not need to: f's work is shared through a counter
        done.wait(lk, [&] { return running == 0; });
        job = nullptr;
        busy = false;
        return true;
    }
};
static HelperPool& helper_pool() {
    static HelperPool* p = new HelperPool();  // never destroyed: its threads wait on it for the life of the module
    return *p;
}
#endif

// f(order[k]) for k < n on up to `threads` threads (the caller works too). Without thread support (a WebAssembly
// build without pthreads, say) std::thread throws and the caller does all the work.
static void par_for(int n, int threads, const int* order, const std::function<void(int)>& f) {
    if (n <= 0) return;
#ifdef ONEOCR_WEBGPU
    // a WebGPU session must run on the thread that owns the device (the module's main thread, which JSPI suspends
    // while the GPU works): with any model role on WebGPU everything runs on the caller, one item after another
    if (g_webgpu.load()) threads = 1;
#endif
    int nt = std::max(1, std::min(threads, n));
    std::atomic<int> next(0);
    auto work = [&]() {
        for (;;) {
            int k = next.fetch_add(1);
            if (k >= n) return;
            f(order ? order[k] : k);
        }
    };
#if defined(__EMSCRIPTEN_PTHREADS__) || defined(LAT_ENGINE)
    std::function<void()> wf = work;
    if (nt > 1 && helper_pool().run(nt - 1, wf)) return;
    work();
#else
    std::vector<std::thread> ts;
    for (int i = 1; i < nt; i++) {
        try {
            ts.emplace_back(work);
        } catch (...) {
            break;
        }
    }
    work();
    for (auto& t : ts) t.join();
#endif
}

// on_resize split over up to `threads` threads by output rows (each output value is computed as on_resize
// computes it, so the result is the same); planar != 0 writes channels first (C x dh x dw).
API int on_resize2(const void* src, int is_u8, int H, int W, int C, float* out, int dh, int dw, const i64* xo,
                   const i64* x1, const float* xa0, const float* xa1, const i64* yo, const i64* y1,
                   const float* yb0, const float* yb1, int planar, int threads) {
    int nb = (i64)dh * dw * C >= (1 << 19) ? std::max(1, std::min(threads, dh / 32)) : 1;
    if (nb <= 1)
        return resize_rows(src, is_u8, H, W, C, out, dh, dw, xo, x1, xa0, xa1, yo, y1, yb0, yb1, 0, dh, planar != 0);
    std::atomic<int> bad(0);
    par_for(nb, nb, nullptr, [&](int k) {
        int a = (int)((i64)dh * k / nb), b = (int)((i64)dh * (k + 1) / nb);
        if (resize_rows(src, is_u8, H, W, C, out, dh, dw, xo, x1, xa0, xa1, yo, y1, yb0, yb1, a, b, planar != 0))
            bad = 1;
    });
    return bad ? -1 : 0;
}

// Intra-op threads for the line models on this thread: 1 while a page's lines run in parallel, more when a stage
// has too few lines to keep the threads busy (set per line by the stage, see line_threads).
static thread_local int g_tl_intra = 1;

// Crop mode (oneocr_core, improved mode): the line read on this thread is not judged by the rejection model (the
// caller says there is text; OneOCR._run_crop does not call line_accepted).
static thread_local bool g_tl_noreject = false;

// The intra-op threads a stage gives each of its n lines on `threads` threads: 1 (the lines run in parallel)
// unless there are at most a quarter as many lines as threads, then up to 8 (one session per model with that
// many threads, made on first use). On x86-64 thread counts do not change ONNX Runtime's results; on ARM64 they
// do for the classifier and the recognizer (research/port/PLAN.md section 9).
static int line_threads(int n, int threads) { return n > 0 && n * 4 <= threads ? std::min(threads, 8) : 1; }

// Lat engine: the CNN half of a line network on the graphics card, for all lines of a page at once (src/lines.inc,
// tools/make_line_models.py). The other half (`tail`) stays here. Without a card, or when the hook declines (false, or
// no features for a line), the whole network runs here as in the original.
struct LineImg { const u8* px; int w; };  // 60 x w x 3
struct LineFeat { std::vector<float> v; int C = 0, H = 0, T = 0; };
// Either the CNN runs there and `tail` here, or `front` here and the output layer there (HeadHook)
struct LineFiles { std::basic_string<ortchar> tail, front; };
typedef int (*LineNetHook)(const std::basic_string<ortchar>& model, LineFiles& f);  // -1: none
// The output layer of n frames of `width` uint8 values: per frame the classes (of `classes`) above `floor`, ascending
struct Likely { std::vector<int> at, id; std::vector<float> v; void clear() { Likely().swap(*this); } void swap(Likely& o) { at.swap(o.at), id.swap(o.id), v.swap(o.v); } };
struct HeadRows { const u8* q; int n; Likely* out; };  // out: frame t's classes are [at[t], at[t + 1])
typedef bool (*HeadHook)(int net, int width, int classes, float floor, const std::vector<HeadRows>& rows);
typedef bool (*LinesHook)(int net, const std::vector<LineImg>& in, const std::vector<LineFeat*>& out);
static LineNetHook g_line_net_hook = nullptr;
static LinesHook g_lines_hook = nullptr;
static HeadHook g_head_hook = nullptr;

// A line read with features from the card is read again here, whole, when a decision about it was close: the text (lead,
// log-probability) or the acceptance (mean); likewise the classifier (class). Of 3670 lines 13 changed their text
// without this, all with a lead under 0.05, and one its acceptance, at 0.001 (tools/line_guard.md).
static const float kNearLead = 0.3f, kNearMean = 0.05f, kNearClass = 0.005f;
static std::atomic<int> g_reread{0}, g_reclass{0};
static const bool g_diag = std::getenv("LAT_DIAG") != nullptr;

// A model session made on first use: one with intra-op threads 1 (lines run in parallel), one with g_tl_intra
// threads when that is more.
struct NSess {
    std::basic_string<ortchar> path;
    int role = -1;  // kRole*
    std::atomic<int> id{-2}, id_mt{-2};
    std::mutex m;
    int net = -1;                        // the part of the network on the card, -1: none
    std::unique_ptr<NSess> tail, front;  // the rest of it (LineFiles)
    bool cnn() const { return net >= 0 && tail; }
    bool head() const { return net >= 0 && front && g_head_hook; }
    void split() {
        LineFiles f;
        if (!g_line_net_hook || path.empty() || (net = g_line_net_hook(path, f)) < 0) return;
        auto make = [&](const std::basic_string<ortchar>& p, std::unique_ptr<NSess>& s) { if (!p.empty()) s.reset(new NSess()), s->path = p, s->role = role; };
        make(f.tail, tail), make(f.front, front);
    }
    int get() {
        int t = g_tl_intra;
        std::atomic<int>& a = t > 1 ? id_mt : id;
        int v = a.load();
        if (v == -2) {
            std::lock_guard<std::mutex> lk(m);
            if (a.load() == -2) a.store(path.empty() ? -1 : ort_session(path.c_str(), t > 1 ? t : 1, role));
            v = a.load();
        }
        // a model that could not be loaded (out of memory at its first use) stays so for this engine (oc_create's
        // notes): the page that needs it fails (PageFail) instead of losing its lines
        if (v < 0 && !path.empty()) page_fail("a model could not be loaded (out of memory?): create a new handle");
        return v;
    }
    void release() {  // (on_eng_free)
        for (std::atomic<int>* a : {&id, &id_mt}) {
            int v = a->exchange(-2);
            if (v >= 0) ort_session_free(v);
        }
        for (NSess* s : {tail.get(), front.get()})
            if (s) s->release();
    }
};

struct NProf {  // a recognizer profile: model sessions, config fields and its vocabulary (OneOCR.vocab / _groups)
    NSess chr, rej, conf;
    int stride = 4, span[4] = {4, 12, -8, 23};
    float RAW = 0, BTH = 0, ARC = 0;
    double rej_thr = 0.5;
    bool has_rej = false;
    int C = 0;
    i64 blank = 0, space = -1, trash = -1, gB = 0;
    std::vector<i64> fold, gcol, rep, gfirst, tokoff;
    std::vector<u8> gsep, ctype, cjk, thai, nonws, tokbuf;
    // accent re-read (improved mode only; empty in the DLL-compatible mode): per class id c, aids[aoff[c]:aoff[c+1]]
    // are the ids of the same letter with marks, pids[poff[c]:poff[c+1]] those of the letter without marks
    std::vector<i64> aoff, aids, poff, pids;
};

struct NEng {  // classifier, line layout and the per-script settings
    NSess cls, lay;
    double thr = 4.1, nontext = 5.0, lay_lo = 2.85, lay_hi = 3.1, hw_min = -2.0, hw_max = 0.0;
    int hw_frames = 3, K = 0;
    float flip_lo = -5.f, flip_hi = 5.f;
    bool reject = true;
    std::vector<int> run_idx, run_min, sprof;
    std::vector<u8> scjk, srtl;
    std::vector<float> calib_k, calib_v;
    std::vector<std::unique_ptr<NProf>> prof;
    std::mutex pm;
    NProf* profile(int i) {
        std::lock_guard<std::mutex> lk(pm);
        return i >= 0 && i < (int)prof.size() ? prof[i].get() : nullptr;
    }
};
static std::vector<NEng*> g_eng;
static std::mutex g_eng_mx;

static NEng* eng_get(int id) {
    std::lock_guard<std::mutex> lk(g_eng_mx);
    return id >= 0 && id < (int)g_eng.size() ? g_eng[id] : nullptr;
}

// Free engine `eng` with every model session it made (oc_destroy; the Python engine keeps its engine for the life
// of the process). Before, an engine and its sessions stayed until the process ended: about 25 MB per oc_create /
// oc_destroy cycle. The slot stays empty (ids are not reused). Not while a page of this engine runs.
API void on_eng_free(int eng) {
    NEng* E = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_eng_mx);
        if (eng < 0 || eng >= (int)g_eng.size()) return;
        E = g_eng[eng];
        g_eng[eng] = nullptr;
    }
    if (!E) return;
    E->cls.release();
    E->lay.release();
    for (auto& P : E->prof) P->chr.release(), P->rej.release(), P->conf.release();
    delete E;
}

// f: thr, nontext_thr, layout lo, layout hi, hw_min, hw_max, hw_frames, flip, upright, reject_lines.
// runs: (script, minimum run) pairs in FRAME_RULE_ORDER. calib: hw_calib keys then values (sorted by key).
// sprof / scjk / srtl: per classifier script, its profile (-1: none yet), CJK flag, right-to-left flag.
API int on_eng_new(const ortchar* cls, const ortchar* lay, const double* f, const int* runs, int nruns,
                   const float* calib, int ncalib, int K, const u8* scjk, const u8* srtl) {
    NEng* E = new NEng();
    if (cls) E->cls.path = cls;
    if (lay) E->lay.path = lay;
    E->cls.role = kRoleCls, E->lay.role = kRoleLay;
    E->cls.split();
    E->thr = f[0], E->nontext = f[1], E->lay_lo = f[2], E->lay_hi = f[3], E->hw_min = f[4], E->hw_max = f[5];
    E->hw_frames = (int)f[6], E->flip_lo = (float)f[7], E->flip_hi = (float)f[8], E->reject = f[9] != 0;
    for (int i = 0; i < nruns; i++) E->run_idx.push_back(runs[2 * i]), E->run_min.push_back(runs[2 * i + 1]);
    E->calib_k.assign(calib, calib + ncalib);
    E->calib_v.assign(calib + ncalib, calib + 2 * ncalib);
    E->K = K;
    E->sprof.assign(K, -1);
    E->scjk.assign(scjk, scjk + K);
    E->srtl.assign(srtl, srtl + K);
    std::lock_guard<std::mutex> lk(g_eng_mx);
    g_eng.push_back(E);
    return (int)g_eng.size() - 1;
}

// iv: C, blank, space (-1: none), trash (-1: none), gB, stride, span[4], has_rej, ngroups.
// dv: RAW, BTH, ARC (log thresholds as float32), rej threshold. Arrays as the Python vocabulary holds them.
API int on_eng_profile(int eng, const ortchar* chr, const ortchar* rej, const ortchar* conf, const i64* iv,
                       const double* dv, const i64* fold, const i64* gcol, const i64* rep, const i64* gfirst,
                       const u8* gsep, const u8* ctype, const u8* cjk, const u8* thai, const u8* nonws,
                       const u8* tokbuf, const i64* tokoff) {
    NEng* E = eng_get(eng);
    if (!E) return -1;
    std::unique_ptr<NProf> P(new NProf());
    if (chr) P->chr.path = chr;
    if (rej) P->rej.path = rej;
    if (conf) P->conf.path = conf;
    P->chr.role = kRoleRec, P->rej.role = kRoleRej, P->conf.role = kRoleConf;
    P->chr.split();
    int C = (int)iv[0], ng = (int)iv[11];
    P->C = C, P->blank = iv[1], P->space = iv[2], P->trash = iv[3], P->gB = iv[4], P->stride = (int)iv[5];
    for (int k = 0; k < 4; k++) P->span[k] = (int)iv[6 + k];
    P->has_rej = iv[10] != 0;
    P->RAW = (float)dv[0], P->BTH = (float)dv[1], P->ARC = (float)dv[2], P->rej_thr = dv[3];
    P->fold.assign(fold, fold + C);
    P->gcol.assign(gcol, gcol + C);
    P->rep.assign(rep, rep + ng);
    P->gfirst.assign(gfirst, gfirst + ng);
    P->gsep.assign(gsep, gsep + ng);
    P->ctype.assign(ctype, ctype + C);
    P->cjk.assign(cjk, cjk + C);
    P->thai.assign(thai, thai + C);
    P->nonws.assign(nonws, nonws + C);
    P->tokoff.assign(tokoff, tokoff + C + 1);
    P->tokbuf.assign(tokbuf, tokbuf + tokoff[C] + 1);
    std::lock_guard<std::mutex> lk(E->pm);
    E->prof.push_back(std::move(P));
    return (int)E->prof.size() - 1;
}

// Accent map of profile prof (improved mode): off has C + 1 offsets into ids. n_read then keeps each line's accent
// ambiguity (on_page_amb).
API int on_eng_profile_accents(int eng, int prof, const i64* off, const i64* ids, const i64* poff, const i64* pids,
                               int C) {
    NEng* E = eng_get(eng);
    if (!E) return -1;
    NProf* P = E->profile(prof);
    if (!P || C != P->C) return -1;
    P->aoff.assign(off, off + C + 1);
    P->aids.assign(ids, ids + off[C]);
    P->poff.assign(poff, poff + C + 1);
    P->pids.assign(pids, pids + poff[C]);
    return 0;
}

static int put_pairs(const std::vector<std::pair<i64, float>>& v, int* n, i64* ids, float* m, i64& used, i64 cap) {
    if (used + (i64)v.size() > cap) return -2;
    *n = (int)v.size();
    for (const auto& x : v) ids[used] = x.first, m[used] = x.second, used++;
    return 0;
}

// The profile a classifier script reads with (script_profile, "Latin" as the default), -1 for none.
API int on_eng_script_profile(int eng, int script, int prof) {
    NEng* E = eng_get(eng);
    if (!E || script < 0 || script >= E->K) return -1;
    std::lock_guard<std::mutex> lk(E->pm);
    E->sprof[script] = prof;
    return 0;
}

struct Run {
    i64 g, a, b, id;  // case group, first frame, last frame, raw id the greedy decoder emits for the run
};
typedef std::vector<Run> NWord;

struct NLat {
    std::vector<i64> st, ky, ast, aky;
    std::vector<float> va, ev, ava;
};

struct NLine {
    // detector line: polygon (m points per side), point pairs n, integer box
    int n = 0, m = 0, x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    std::vector<float> up, lo;
    // crop (60 rows, uint8 RGB) and its crop -> image mapping
    int st = 0, cw = 0;
    std::vector<u8> crop, rcrop;  // rcrop: the crop read (rotated); empty when that is crop itself
    std::vector<u8> gin;          // the image a network on the card reads, when that is not the crop
    LineFeat cf, rf;              // features from the card: classifier, recognizer
    std::vector<u8> hq;           // the output layer's input (frames x width)
    Likely hs;                    // then its result
    float lead = INFINITY;        // see read_lead (only when rf was used)
    bool lay_done = false;        // the line direction is known (read_front)
    bool piece = false;
    float A[6] = {0}, mx0 = 0, my0 = 0;
    std::vector<float> mt, mi;
    int ntri = 0;
    // classifier
    int script = -1, cat = 0, style = 0;
    bool has_sconf = false;
    std::vector<float> sc;
    float hw = 0, flip = 0, sconf = 0;
    // read
    bool read = false, flipped = false, text = false, acc = true, has_mean = false, thai = false;
    int prof = -1, layout = 1, T = 0, C = 0;
    float mean = 0;
    float amb = -INFINITY;  // accent ambiguity (profile with an accent map only, see n_read)
    std::vector<std::pair<i64, float>> acand, amark;  // marked letters near the letter read / read, with margins
    // run substitution (accent map only, see n_read): per greedy run its id's best log prob over the run (rmx); the
    // (run, marked form) pairs within kMarkLo of the frames' best class (rsr, rsi) and their margins (rsm)
    std::vector<float> rmx, rsm;
    std::vector<i64> rsr, rsi;
    OrtOutT lp;  // recognizer output (T x C), in ONNX Runtime's buffer
    std::vector<i64> rid;
    std::vector<NWord> words;
    bool has_lat = false, has_wf0 = false;
    NLat lat;
    std::vector<float> wf0;
    std::vector<int> wg0;
    // result
    bool res = false, has_conf = false;
    float q[8] = {0}, angle = 0;
    std::vector<float> boxes, oconf, fconf;
    std::vector<int> fwgt, fn;
    std::vector<i64> fids;
};

struct NPage {
    NEng* E = nullptr;
    const u8* rgb = nullptr;  // H x W x 3, owned by the caller until on_page_free
    int H = 0, W = 0;
    std::vector<NLine> L;
    PageFail fail;  // failures of the line work (see PageFail)
};

static void line_exception(NLine& L, const std::exception& e) noexcept {
    L.st = -9;
    page_fail(e.what());
}
static void line_exception(NLine& L) noexcept {
    L.st = -9;
    page_fail("unknown exception");
}

// Python slice a[start:stop] of a length-n axis: first index and length.
static inline void py_slice(i64 start, i64 stop, i64 n, i64& a, i64& len) {
    if (start < 0) start = std::max<i64>(start + n, 0);
    else if (start > n) start = n;
    if (stop < 0) stop = std::max<i64>(stop + n, 0);
    else if (stop > n) stop = n;
    a = start;
    len = stop > start ? stop - start : 0;
}

static inline int np_argmax_f(const float* a, int n) {
    int k = 0;
    float mx = a[0];
    if (mx != mx) return 0;
    for (int i = 1; i < n; i++) {
        float v = a[i];
        if (v != v) return i;
        if (v > mx) mx = v, k = i;
    }
    return k;
}

// _chw: float32(img) * float32(1 / 255) as 3 x h x w
static void chw_u8(const u8* img, int h, int w, std::vector<float>& x) {
    const float inv = (float)(1.0 / 255.0);
    i64 hw = (i64)h * w;
    x.resize((size_t)(3 * hw));
    for (int c = 0; c < 3; c++) {
        float* o = x.data() + c * hw;
        for (i64 i = 0; i < hw; i++) o[i] = (float)img[3 * i + c] * inv;
    }
}

// _invert_affine_f32: cv::invertAffineTransform on a CV_32F matrix as the DLL's OpenCV computes it
static void inv_affine_f32(const float M[6], float out[6]) {
    float D = M[0] * M[4] - M[1] * M[3];
    D = D != 0 ? 1.0f / D : 0.0f;
    float a11 = M[4] * D, a22 = M[0] * D, a12 = -M[1] * D, a21 = -M[3] * D;
    double b1 = -(double)a11 * (double)M[2] - (double)a12 * (double)M[5];
    double b2 = -(double)a21 * (double)M[2] - (double)a22 * (double)M[5];
    out[0] = a11, out[1] = a12, out[2] = (float)b1, out[3] = a21, out[4] = a22, out[5] = (float)b2;
}

// _rotation_bounds: cv::RotatedRect(0, (cols, rows), angle).boundingRect2f() width and height
static void rotation_bounds(int cols, int rows, double angle, float& bw, float& bh) {
    double r = (double)(float)angle * 3.141592653589793 / 180;
    float b = (float)std::cos(r) * 0.5f, a = (float)std::sin(r) * 0.5f;
    float W = (float)cols, H = (float)rows;
    float p0x = -a * H - b * W, p0y = b * H - a * W;
    float p1x = a * H - b * W, p1y = -b * H - a * W;
    float xs[4] = {p0x, p1x, -p0x, -p1x}, ys[4] = {p0y, p1y, -p0y, -p1y};
    float xmx = xs[0], xmn = xs[0], ymx = ys[0], ymn = ys[0];
    for (int i = 1; i < 4; i++) {  // Python max / min: the first of equal values, NaN never replaces
        if (xs[i] > xmx) xmx = xs[i];
        if (xs[i] < xmn) xmn = xs[i];
        if (ys[i] > ymx) ymx = ys[i];
        if (ys[i] < ymn) ymn = ys[i];
    }
    bw = xmx - xmn;
    bh = ymx - ymn;
}

static inline bool trunc_i64(float v, i64& out) {
    if (!(std::fabs(v) < 9.0e18f)) return false;
    out = (i64)v;
    return true;
}

// rectify_rect (0x52b950). Returns 1 with the crop, 0 when Python's rectify_rect gives None, -1 for Python.
static int n_rectify_rect(const NPage& pg, NLine& L) {
    const int Hh = pg.H, Ww = pg.W, height = 60;
    i64 x0 = std::max(L.x0, 0), y0 = std::max(L.y0, 0), x1 = std::min(L.x1, Ww - 1), y1 = std::min(L.y1, Hh - 1);
    i64 pr, rows, pc, cols;
    py_slice(y0, y1 + 1, Hh, pr, rows);
    py_slice(x0, x1 + 1, Ww, pc, cols);
    const float* up = L.up.data();
    const float* lo = L.lo.data();
    int m = L.m;
    double qd[4][2] = {{up[0], up[1]}, {up[2 * m - 2], up[2 * m - 1]}, {lo[0], lo[1]}, {lo[2 * m - 2], lo[2 * m - 1]}};
    float q[4][2];
    for (int i = 0; i < 4; i++)
        for (int c = 0; c < 2; c++) {
            double v = qd[i][c];
            if (!std::isfinite(v) || std::fabs(v) > 1e7) return -1;
            double lo_ = c ? (double)y0 : (double)x0, hi_ = c ? (double)y1 : (double)x1;
            v = std::trunc(v);
            v = v > lo_ ? v : lo_;  // np.clip: maximum then minimum
            v = v < hi_ ? v : hi_;
            q[i][c] = (float)(v - lo_);
        }
    double a1 = std::atan2((double)(q[2][1] - q[3][1]), (double)(q[2][0] - q[3][0]));
    double a2 = std::atan2((double)(q[1][1] - q[0][1]), (double)(q[1][0] - q[0][0]));
    double ang = (a1 + a2) * 0.5 * 57.29577951308232;
    // the patch, contiguous
    std::vector<u8> patch((size_t)(rows * cols * 3));
    for (i64 y = 0; y < rows; y++)
        std::memcpy(patch.data() + y * cols * 3, pg.rgb + ((pr + y) * Ww + pc) * 3, (size_t)cols * 3);
    float M[6] = {1, 0, 0, 0, 1, 0};
    const std::vector<u8>* rot = &patch;
    std::vector<u8> rbuf;
    i64 rrows = rows, rcols = cols;
    if (ang != 0 && std::min(rows, cols) >= 3) {
        double cx = (double)((float)(cols - 1) * 0.5f), cy = (double)((float)(rows - 1) * 0.5f);
        double t = ang * 3.141592653589793 / 180;
        double al = std::cos(t), be = std::sin(t);
        M[0] = (float)al, M[1] = (float)be, M[2] = (float)((1 - al) * cx - be * cy);
        M[3] = (float)-be, M[4] = (float)al, M[5] = (float)(be * cx + (1 - al) * cy);
        float bw, bh;
        rotation_bounds((int)cols, (int)rows, ang, bw, bh);
        M[2] = (bw - (float)cols) * 0.5f + M[2];
        M[5] = (bh - (float)rows) * 0.5f + M[5];
        if (!(bw >= 0 && bw < 1e6f && bh >= 0 && bh < 1e6f)) return -1;
        int dw = (int)std::nearbyint(bw), dh = (int)std::nearbyint(bh);
        if (dw <= 0 || dh <= 0) return -1;
        double M64[6];
        for (int i = 0; i < 6; i++) M64[i] = M[i];
        std::vector<short> xy((size_t)dw * dh * 2);
        std::vector<unsigned short> tab((size_t)dw * dh);
        if (on_warp_map(M64, dw, dh, xy.data(), tab.data()) != 0) return -1;
        rbuf.resize((size_t)dw * dh * 3);
        const u8 cval[4] = {255, 255, 255, 255};
        cv_remap_u8(patch.data(), (int)cols, (int)rows, 3, xy.data(), tab.data(), dw, dh, cval, rbuf.data());
        rot = &rbuf;
        rrows = dh, rcols = dw;
    }
    i64 xs[4], ys[4];
    for (int i = 0; i < 4; i++) {
        float X = (M[1] * q[i][1] + M[0] * q[i][0]) + M[2];
        float Y = (M[3] * q[i][0] + M[4] * q[i][1]) + M[5];
        if (!trunc_i64(X, xs[i]) || !trunc_i64(Y, ys[i])) return -1;
    }
    i64 mx = std::min(std::min(xs[0], xs[1]), std::min(xs[2], xs[3]));
    i64 my = std::min(std::min(ys[0], ys[1]), std::min(ys[2], ys[3]));
    i64 w = std::max<i64>(std::max(std::max(xs[0], xs[1]), std::max(xs[2], xs[3])) - mx, 1);
    i64 h = std::max<i64>(std::max(std::max(ys[0], ys[1]), std::max(ys[2], ys[3])) - my, 1);
    i64 ry, rh, rx, rw;
    py_slice(std::max<i64>(my, 0), std::min(my + h, rrows), rrows, ry, rh);
    py_slice(std::max<i64>(mx, 0), std::min(mx + w, rcols), rcols, rx, rw);
    if (rh == 0 || rw == 0) return 0;
    double owd = (double)rw * ((double)height / (double)rh);
    if (!(owd < 1e7)) return -1;
    int ow = std::max((int)owd, 1);
    // crop -> patch: invert (scale * M shifted by the ROI origin), float32
    float A[6] = {M[0], M[1], M[2] - (float)mx, M[3], M[4], M[5] - (float)my};
    float s = (float)((double)height / (double)rh);
    for (int i = 0; i < 6; i++) A[i] = A[i] * s;
    inv_affine_f32(A, L.A);
    L.piece = false;
    L.mx0 = (float)x0, L.my0 = (float)y0;
    std::vector<u8> roi((size_t)(rh * rw * 3));
    for (i64 y = 0; y < rh; y++)
        std::memcpy(roi.data() + y * rw * 3, rot->data() + ((ry + y) * rcols + rx) * 3, (size_t)rw * 3);
    L.cw = ow;
    L.crop.resize((size_t)height * ow * 3);
    cv_resize_u8(roi.data(), (int)rw, (int)rh, 3, L.crop.data(), ow, height);
    return 1;
}

// crop_line's polygon branch: rectify_polygon_u8 with its PieceMapper
static int n_rectify_poly(const NPage& pg, NLine& L) {
    int m = L.m;
    if (m < 2 || m > 64) return -1;
    std::vector<float> bot((size_t)2 * m);
    for (int i = 0; i < m; i++) bot[2 * i] = L.lo[2 * (m - 1 - i)], bot[2 * i + 1] = L.lo[2 * (m - 1 - i) + 1];
    int W = on_rect_width(L.up.data(), bot.data(), m, 60);
    if (W < 1) return -1;
    L.mx0 = (float)L.x0, L.my0 = (float)L.y0;
    L.crop.resize((size_t)60 * W * 3);
    L.mt.resize((size_t)12 * m);
    L.mi.resize((size_t)20 * m);
    int k = on_rectify_poly(pg.rgb, 1, pg.H, pg.W, 3, L.up.data(), bot.data(), m, 60, W, L.mx0, L.my0,
                            L.crop.data(), L.mt.data(), L.mi.data());
    if (k < 0) return -1;
    L.ntri = k;
    L.piece = true;
    L.cw = W;
    return 1;
}

static int out_index(const OrtSess* S, const char* name) {
    for (size_t i = 0; i < S->out.size(); i++)
        if (S->out[i] == name) return (int)i;
    return -1;
}

// script_by_margin: the argmax script if it beats every other score by thr (nontext for NonText), else -1
static int script_by_margin(const float* sc, int K, double thr, double nontext) {
    int k = np_argmax_f(sc, K);
    double t = k == 0 ? nontext : thr;
    for (int j = 0; j < K; j++)
        if (j != k && (double)(float)(sc[k] - sc[j]) < t) return -1;
    return k;
}

// classify (+ decide_script, line_category, line_style). Returns 1, or -1 for Python.
// Whether script_by_margin's answer for these scores was close
static bool script_near(const float* sc, int K, double thr, double nontext) {
    int k = np_argmax_f(sc, K);
    double t = k == 0 ? nontext : thr;
    for (int j = 0; j < K; j++)
        if (j != k && (sc[k] - sc[j] < kNearClass || std::fabs((double)(sc[k] - sc[j]) - t) < kNearClass)) return true;
    return false;
}
static std::vector<OrtIn> feat_in(LineFeat& f) { return {{"convfeat", f.v.data(), f.v.size() * 4, {1, f.C, f.H, f.T}, 1}}; }

static int n_classify(NEng& E, NLine& L) {
    const bool half = !L.cf.v.empty();
    int sid = half ? E.cls.tail->get() : E.cls.get();
    OrtSess* S = ort_sess(sid);
    if (!S) return -1;
    std::vector<float> x;
    std::vector<OrtOutT> outs;
    std::vector<OrtIn> ins;
    if (half) {
        ins = feat_in(L.cf);
    } else {
    const u8* img = L.crop.data();
    int w = L.cw, h = 60;
    std::vector<u8> small;
    if (w < 16) {
        small.resize((size_t)16 * 60 * 3);
        cv_resize_u8(img, w, 60, 3, small.data(), 16, 60);
        img = small.data(), w = 16;
    }
    chw_u8(img, h, w, x);
    ins = {{"data", x.data(), x.size() * 4, {1, 3, h, w}, 1}};
    }
    {
        ProfT pt(1);
        if (!ort_run(S, ins, outs)) return -1;
    }
    LineFeat().v.swap(L.cf.v);
    int isc = out_index(S, "script_id_score"), ipf = out_index(S, "script_id_perframe_predict");
    int ihw = out_index(S, "hwpc_score"), ifl = out_index(S, "flip_score"), ihf = out_index(S, "hwpc_perframe_predict");
    if (isc < 0 || ipf < 0 || ihw < 0 || ifl < 0 || ihf < 0) return -1;
    const std::vector<float>& sc = outs[isc].v;
    int K = (int)sc.size();
    if (K != E.K || outs[ihw].v.empty() || outs[ifl].v.empty()) return -1;
    L.sc = sc;
    L.hw = outs[ihw].v[0];
    L.flip = outs[ifl].v[0];
    if (half) {
        auto near_to = [](double v, double t) { return std::fabs(v - t) < kNearClass; };
        bool close = script_near(sc.data(), K, E.thr, E.nontext) || near_to(L.flip, E.flip_lo) || near_to(L.flip, E.flip_hi) ||
                     near_to(L.hw, E.hw_min) || near_to(L.hw, E.hw_max);
        const std::vector<float>&pf = outs[ipf].v, &hf = outs[ihf].v;
        if (!close && script_by_margin(sc.data(), K, E.thr, E.nontext) < 0)
            for (size_t t = 0; t + K <= pf.size() && !close; t += K) close = script_near(&pf[t], K, E.thr, E.nontext);
        if (!close && L.hw <= E.hw_min)
            for (size_t t = 0; t + 1 < hf.size() && !close; t += 2) close = near_to((double)(float)(hf[t] - hf[t + 1]), E.hw_max);
        if (close) return g_reclass++, n_classify(E, L);  // (the features are gone: the whole network, here)
    }
    // decide_script
    int s = script_by_margin(sc.data(), K, E.thr, E.nontext);
    if (s < 0) {
        const std::vector<float>& pf = outs[ipf].v;
        if (pf.size() % K) return -1;
        int nf = (int)(pf.size() / K);
        std::vector<int> fr(nf);
        for (int t = 0; t < nf; t++) fr[t] = script_by_margin(pf.data() + (size_t)t * K, K, E.thr, E.nontext);
        int best = 0;
        for (size_t r = 0; r < E.run_idx.size(); r++) {
            int idx = E.run_idx[r], mn = E.run_min[r], run = 0, cur = 0;
            for (int t = 0; t < nf; t++) {
                cur = fr[t] == idx ? cur + 1 : 0;
                run = std::max(run, cur);
            }
            int ex = run > mn ? run - mn : 0;
            if (ex > best) best = ex, s = idx;
        }
    }
    L.script = s;
    // line_category: 1 printed, 2 handwritten, 0 unknown
    auto band = [&](double v) { return v <= E.hw_min ? 1 : (v <= E.hw_max ? 0 : 2); };
    int v = band((double)L.hw);
    if (v == 1) {
        const std::vector<float>& pf = outs[ihf].v;
        int run = 0, best = 0;
        for (size_t t = 0; t < pf.size() / 2; t++) {
            if (band((double)(float)(pf[2 * t] - pf[2 * t + 1])) == 2)
                run++;
            else
                best = std::max(best, run), run = 0;
        }
        v = std::max(best, run) > E.hw_frames ? 0 : 1;
    }
    L.cat = v;
    // line_style: style and the calibration value at the first key >= sigmoid(hw)
    float p = 1.0f / (dll_expf(-L.hw) + 1.0f);
    L.style = v != 2;
    L.has_sconf = false;
    for (size_t i = 0; i < E.calib_k.size(); i++)
        if (p <= E.calib_k[i]) {
            L.sconf = E.calib_v[i];
            L.has_sconf = true;
            break;
        }
    return 1;
}

static const double PI_D = 3.141592653589793;

// CPython's math.atan2 (m_atan2): its own answers for NaN, infinities and zero y, libm's atan2 otherwise
static double py_atan2(double y, double x) {
    if (std::isnan(x) || std::isnan(y)) return NAN;
    if (std::isinf(y)) {
        if (std::isinf(x)) return std::copysign(std::copysign(1., x) == 1. ? 0.25 * PI_D : 0.75 * PI_D, y);
        return std::copysign(0.5 * PI_D, y);
    }
    if (std::isinf(x) || y == 0.) return std::copysign(std::copysign(1., x) == 1. ? 0. : PI_D, y);
    return std::atan2(y, x);
}

static void rotate180(const u8* src, int w, int h, std::vector<u8>& dst) {
    dst.resize((size_t)w * h * 3);
    for (int y = 0; y < h; y++) {
        const u8* s = src + (size_t)(h - 1 - y) * w * 3;
        u8* d = dst.data() + (size_t)y * w * 3;
        for (int x = 0; x < w; x++) std::memcpy(d + 3 * x, s + 3 * (w - 1 - x), 3);
    }
}

// split_punct (0x4f9840): a run of two or more type-7 characters becomes a word of its own
static void split_punct(const std::vector<NWord>& words, const NProf& P, std::vector<NWord>& out) {
    out.clear();
    for (const NWord& w : words) {
        int n = (int)w.size();
        if (n < 2) {
            out.push_back(w);
            continue;
        }
        NWord cur;
        int run = 0;
        for (int k = 0; k < n; k++) {
            if (P.ctype[w[k].id] == 7) {
                run++;
                if (run == 1 && k > 0 && k < n - 1 && P.ctype[w[k - 1].id] != 7 && P.ctype[w[k + 1].id] == 7) {
                    out.push_back(cur);
                    cur.clear();
                }
            } else {
                if (run > 1) {
                    out.push_back(cur);
                    cur.clear();
                }
                run = 0;
            }
            cur.push_back(w[k]);
        }
        if (!cur.empty()) out.push_back(cur);
    }
}

// Own: the classes a line's lp holds when that is not all of them (ascending ids), with their keys
struct Own { std::vector<i64> ids, fold, gcol; int blank = 0; };
static void n_lattice(const NProf& P, NLine& L, const Own* own = nullptr) {
    if (L.has_lat) return;
    int T = L.T;
    i64 cap = 8 * (i64)T + 64;
    NLat& A = L.lat;
    for (;;) {
        A.st.resize(T + 1), A.ast.resize(T + 1);
        A.ky.resize(cap), A.aky.resize(cap), A.va.resize(cap), A.ev.resize(cap), A.ava.resize(cap);
        i64 need = lattice(L.lp.p, T, L.C, own ? own->fold.data() : P.fold.data(), P.RAW, P.BTH, P.ARC, own ? own->blank : (int)P.blank, P.blank, cap, A.st.data(),
                              A.ky.data(), A.va.data(), A.ev.data(), A.ast.data(), A.aky.data(), A.ava.data());
        if (need <= cap) break;
        cap = need;
    }
    L.has_lat = true;
}

static uint64_t fnv_key(i64 k) {
    uint32_t u = (uint32_t)(k & 0xFFFFFFFF);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < 4; i++) {
        h ^= (u >> (8 * i)) & 0xFF;
        h *= 0x100000001B3ULL;
    }
    return h;
}

// _msvc_order: iteration order of an MSVC unordered_map<int, float> after inserting `keys` (distinct, in order)
static void msvc_order(const std::vector<i64>& keys, std::vector<i64>& order) {
    order.clear();
    std::vector<std::pair<uint64_t, i64>> first;  // bucket -> key of its first node
    uint64_t nb = 8;
    auto place = [&](i64 k) {
        uint64_t b = fnv_key(k) & (nb - 1);
        for (auto& e : first)
            if (e.first == b) {
                order.insert(std::find(order.begin(), order.end(), e.second), k);
                e.second = k;
                return;
            }
        order.push_back(k);
        first.push_back({b, k});
    };
    for (i64 k : keys) {
        uint64_t n = order.size() + 1;
        if ((float)n / (float)nb > 1.0f) {
            uint64_t req = std::max<uint64_t>(8, n);
            uint64_t nb2 = (nb < 512 && nb * 8 >= req) ? nb * 8 : req;
            int bl = 0;
            for (uint64_t x = (nb2 - 1) | 1; x; x >>= 1) bl++;
            nb = 1ULL << bl;
            std::vector<i64> old;
            old.swap(order);
            first.clear();
            for (i64 key : old) place(key);
        }
        place(k);
    }
}

// _char_stats (on_char_stats with the map-order rule for ties)
static int n_char_stats(const NLat& A, int T, const std::vector<Run>& chars, const NProf& P, std::vector<float>& pq,
                        std::vector<i64>& top) {
    int nc = (int)chars.size();
    pq.assign((size_t)4 * nc, 0.0f);
    top.assign(nc, -1);
    std::vector<i64> uk, ord;
    std::vector<float> us;
    for (int c = 0; c < nc; c++) {
        i64 a = chars[c].a, b = chars[c].b, g = chars[c].g;
        if (a < 0 || b < a || b >= T || g < 0 || g >= (i64)P.rep.size()) return -1;
        float fr = (float)(b - a + 1);
        uk.clear();
        us.clear();
        for (i64 i = A.st[a]; i < A.st[b + 1]; i++) {
            float x = A.ev[i] / fr;
            i64 k = A.ky[i];
            size_t j = 0;
            while (j < uk.size() && uk[j] != k) j++;
            if (j == uk.size()) uk.push_back(k), us.push_back(0.0f);
            us[j] = us[j] + x;
        }
        i64 r = P.rep[g];
        float p = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, mx = 0.0f;
        for (size_t j = 0; j < uk.size(); j++) {
            float s = us[j];
            if (uk[j] == r) p = s;
            if (uk[j] == P.blank) q1 = s;
            if (uk[j] == P.space) q2 = s;
            q3 = np_max(q3, uk[j] != r ? s : 0.0f);
            mx = np_max(mx, s);
        }
        int nwin = 0;
        i64 t = -1;
        for (size_t j = 0; j < uk.size(); j++)
            if (us[j] == mx && us[j] > 0.0f) nwin++, t = uk[j];
        if (nwin > 1) {
            msvc_order(uk, ord);
            for (i64 k : ord) {
                size_t j = std::find(uk.begin(), uk.end(), k) - uk.begin();
                if (us[j] == mx && us[j] > 0.0f) {
                    t = k;
                    break;
                }
            }
        }
        float* o = pq.data() + 4 * (size_t)c;
        o[0] = p, o[1] = q1, o[2] = q2, o[3] = q3;
        top[c] = t;
    }
    return 0;
}

static inline void tok_append(const NProf& P, i64 id, std::string& s) {
    s.append((const char*)P.tokbuf.data() + P.tokoff[id], (size_t)(P.tokoff[id + 1] - P.tokoff[id]));
}

// _word_features: the 21 features (float32, word after word) and the rejection weight of each word
static int n_features(const NProf& P, NLine& L, const std::vector<NWord>& words, std::vector<float>& F,
                      std::vector<int>& G) {
    n_lattice(P, L);
    int T = L.T, nw = (int)words.size();
    std::vector<Run> chars;
    for (const NWord& w : words) chars.insert(chars.end(), w.begin(), w.end());
    std::vector<float> pq;
    std::vector<i64> top;
    if (n_char_stats(L.lat, T, chars, P, pq, top) != 0) return -1;
    std::vector<float> nbm(nw, 0.0f), nbf(nw, 0.0f), scs(20);
    std::vector<i64> nbd(nw, 0), d2(nw), lens(nw), off(21);
    std::vector<u8> nbv(nw, 0), sbuf(4096);
    G.assign(nw, 0);
    std::string word, alt;
    i64 ntok = (i64)P.tokoff.size() - 1;
    size_t c0 = 0;
    for (int i = 0; i < nw; i++) {
        const NWord& w = words[i];
        if (w.empty()) return -1;
        i64 s = i == 0 ? 0 : (words[i - 1].back().b + w[0].a) / 2 + 1;
        i64 e = i == nw - 1 ? T - 1 : (w.back().b + words[i + 1][0].a) / 2;
        const i64* tp = top.data() + c0;
        c0 += w.size();
        word.clear();
        for (const Run& r : w) tok_append(P, P.rep[r.g], word);
        alt.clear();
        if (tp[0] >= 0 && tp[0] != P.blank && tp[0] != P.space) tok_append(P, tp[0], alt);
        for (size_t j = 1; j < w.size(); j++) {
            i64 k = tp[j], prev = tp[j - 1];
            if (k < 0 || k == P.blank || (k == prev && w[j].a == w[j - 1].b + 1)) continue;
            if (k == P.space)
                alt.push_back(' ');
            else
                tok_append(P, k, alt);
        }
        i64 n;
        for (;;) {
            n = on_nbest(L.lat.ast.data(), L.lat.aky.data(), L.lat.ava.data(), (int)s, (int)e, P.blank, P.space,
                         P.tokbuf.data(), P.tokoff.data(), ntok, 20, sbuf.data(), (i64)sbuf.size(), off.data(),
                         scs.data());
            if (n >= -1) break;
            sbuf.resize((size_t)(-n - 1));
        }
        if (n < 0) return -1;
        if (n > 0) {
            float matched = scs[n - 1];
            for (i64 k = 0; k < n; k++)
                if ((size_t)(off[k + 1] - off[k]) == word.size() &&
                    std::memcmp(sbuf.data() + off[k], word.data(), word.size()) == 0)
                    matched = scs[k];
            nbv[i] = 1;
            nbm[i] = matched;
            nbf[i] = scs[0];
            nbd[i] = on_levenshtein((const char*)sbuf.data() + off[0], (int)(off[1] - off[0]), word.data(),
                                    (int)word.size());
        }
        d2[i] = on_levenshtein(alt.data(), (int)alt.size(), word.data(), (int)word.size());
        lens[i] = (i64)w.size();
        G[i] = (int)w.size();
        if (w.size() > 1 && P.ctype[P.gfirst[w[0].g]] == 7 && P.ctype[P.gfirst[w[1].g]] == 7) G[i] = 1;
    }
    F.assign((size_t)21 * nw, 0.0f);
    if (nw && on_rej_features(pq.data(), (int)chars.size(), lens.data(), nw, nbm.data(), nbf.data(), nbd.data(),
                              nbv.data(), d2.data(), (float)-20.7232666015625, F.data()) != 0)
        return -1;
    return 0;
}

// p[1] of a 21-feature word model (Rejection / Confidence)
static bool word_model(OrtSess* S, const float* f, float& out) {
    std::vector<OrtOutT> outs;
    std::vector<OrtIn> ins = {{"data", (void*)f, 21 * 4, {1, 21, 1, 1}, 1}};
    if (!ort_run(S, ins, outs) || outs.empty() || outs[0].v.size() < 2) return false;
    out = outs[0].v[1];
    return true;
}

// At most kCjkMax CJK lines are read at once (process-wide): with its ~9000-symbol output a CJK recognizer run
// holds ~70 MB, so a page of them on every thread would peak far above oneocr.dll. Other scripts' lines are
// small and run on all threads. Only the timing changes, never a result.
static const int kCjkMax = 8;
static const float kMarkLo = -5.0f;  // margins kept for run substitution and the page dictionary (OneOCR.MARK_LO)
static std::mutex g_cjk_mx;
static std::condition_variable g_cjk_cv;
static int g_cjk_n = 0;
struct CjkGate {
    bool on;
    explicit CjkGate(bool c) : on(c) {
        if (!on) return;
        std::unique_lock<std::mutex> lk(g_cjk_mx);
        g_cjk_cv.wait(lk, [] { return g_cjk_n < kCjkMax; });
        g_cjk_n++;
    }
    ~CjkGate() {
        if (!on) return;
        {
            std::lock_guard<std::mutex> lk(g_cjk_mx);
            g_cjk_n--;
        }
        g_cjk_cv.notify_one();
    }
};

// The line direction network (CJK): L.layout from the crop `cr`
static bool line_direction(NEng& E, NLine& L, const u8* cr) {
    OrtSess* S = ort_sess(E.lay.get());
    if (!S) return false;
    std::vector<float> x;
    std::vector<OrtOutT> outs;
    chw_u8(cr, 60, L.cw, x);
    std::vector<OrtIn> ins = {{"data", x.data(), x.size() * 4, {1, 3, 60, L.cw}, 1}};
    ProfT pt(2);
    if (!ort_run(S, ins, outs)) return false;
    int io = out_index(S, "line_layout_score");
    if (io < 0 || outs[io].v.empty()) return false;
    double s = outs[io].v[0];
    L.layout = s <= E.lay_lo ? 2 : (s <= E.lay_hi ? 0 : 1);
    return true;
}

// How far a reading is from another text: the least lead (log-probability) of a frame's best class over the next one,
// over the frames where that next class would change the text. The recurrent layers quantize their input anew for every
// line, so even the last bit of the card's floats moves these scores by some tenths (tools/line_guard.md).
static float read_lead(const float* lp, int T, int C, const i64* am, i64 blank, i64 space, i64 trash) {
    float least = INFINITY;
    auto top = [](const float* v, i64 a, i64 b, float m) {
        __m128 x = _mm_set1_ps(m);
        for (; a + 4 <= b; a += 4) x = _mm_max_ps(x, _mm_loadu_ps(v + a));
        float q[4];
        _mm_storeu_ps(q, x);
        m = std::max(std::max(q[0], q[1]), std::max(q[2], q[3]));
        for (; a < b; a++) m = std::max(m, v[a]);
        return m;
    };
    for (int t = 0; t < T; t++) {
        const float* r = lp + (size_t)t * C;
        const i64 a = am[t], skip = a == space ? trash : -1;  // (trash is read as a space)
        i64 lo = std::min(a, skip < 0 ? a : skip), hi = std::max(a, skip);
        float m = top(r, 0, lo, -INFINITY);
        m = top(r, lo + 1, hi, m), m = top(r, hi + 1, C, m);
        float best = skip >= 0 ? std::max(r[a], r[skip]) : r[a], d = best - m;
        if (!(d < least)) continue;
        i64 b = 0;
        while (b < C && (r[b] != m || b == a || b == skip)) b++;
        if (b == trash && trash >= 0) b = space;
        auto text = [&](i64 x, i64* o) {
            i64 s[3] = {t ? am[t - 1] : blank, x, t + 1 < T ? am[t + 1] : blank}, last = -1;
            int n = 0;
            for (i64 c : s) {
                if (c != last && c != blank) o[n++] = c;
                last = c;
            }
            return n;
        };
        i64 u[3], v[3];
        int nu = text(a, u), nv = text(b, v);
        if (nu != nv || !std::equal(u, u + nu, v)) least = d;
    }
    return least;
}

// read_line from the crop on: rotation, line layout (CJK), recognizer, trash_to_space, greedy runs, the decoder's
// words, line_accepted. Returns 1, -1 for Python, or 2: too close a call for features from the card, read it again
// without them.
static int n_read(NEng& E, NProf& P, NLine& L, bool flipped, bool cjk) {
    CjkGate gate(cjk);
    L.read = false, L.res = false, L.thai = false, L.has_lat = false, L.has_wf0 = false;
    L.flipped = flipped;
    if (flipped)
        rotate180(L.crop.data(), L.cw, 60, L.rcrop);
    else
        std::vector<u8>().swap(L.rcrop);
    const u8* cr = L.rcrop.empty() ? L.crop.data() : L.rcrop.data();
    std::vector<float> x;
    std::vector<OrtOutT> outs;
    if (!L.lay_done) L.layout = 1;
    if (cjk && !L.lay_done && !line_direction(E, L, cr)) return -1;
    L.lay_done = false;
    int stride = P.stride;
    if (stride <= 0 || (P.trash >= 0 && P.space < 0)) return -1;
    int width = (L.cw / stride + 1) * stride;
    int32_t sl = width / stride;
    const bool top = !L.hs.at.empty();  // the output layer has run (read_heads)
    const bool half = !L.rf.v.empty();  // (`top` is exact up to the last bits of the scores: nothing follows that layer)
    Own own;
    std::vector<float> olp;
    int T = 0, C = 0;
    if (top) {
        T = (int)L.hs.at.size() - 1;
        std::vector<i64>& ids = own.ids;
        ids.assign(L.hs.id.begin(), L.hs.id.end());
        ids.push_back(P.blank), ids.push_back(P.space);
        if (P.trash >= 0) ids.push_back(P.trash);
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        if (ids[0] < 0) return -1;
        C = (int)ids.size();
        auto at = [&](i64 c) { return (int)(std::lower_bound(ids.begin(), ids.end(), c) - ids.begin()); };
        for (i64 c : ids) own.fold.push_back(P.fold[c]), own.gcol.push_back(P.gcol[c]);
        own.blank = at(P.blank);
        olp.assign((size_t)T * C, -1e30f);
        for (int t = 0; t < T; t++) {
            if (L.hs.at[t] == L.hs.at[t + 1]) return 2;  // (no class above the floor: does not happen)
            for (int k = L.hs.at[t]; k < L.hs.at[t + 1]; k++) olp[(size_t)t * C + at(L.hs.id[k])] = L.hs.v[k];
        }
        L.T = T, L.C = C;
        L.lp.reset();
        L.lp.p = olp.data();
        L.hs.clear();
    } else {
    OrtSess* S = ort_sess(half ? P.chr.tail->get() : P.chr.get());
    if (!S) return -1;
    std::vector<OrtIn> ins;
    if (half) {
        ins = feat_in(L.rf);
    } else {
        std::vector<u8> rs((size_t)width * 60 * 3);
        cv_resize_u8(cr, L.cw, 60, 3, rs.data(), width, 60);
        chw_u8(rs.data(), 60, width, x);
        ins = {{"data", x.data(), x.size() * 4, {1, 3, 60, width}, 1}, {"seq_lengths", &sl, 4, {1}, 6}};
    }
    {
        ProfT pt(3);
        if (!ort_run(S, ins, outs, 0) || outs.empty()) return -1;
    }
    LineFeat().v.swap(L.rf.v);
    const OrtOutT& o = outs[0];
    if (o.shape.size() != 3 || o.shape[1] != 1 || o.shape[0] < 1 || o.shape[2] != P.C) return -1;
    T = (int)o.shape[0], C = (int)o.shape[2];
    L.T = T, L.C = C;
    L.lp = std::move(outs[0]);
    }
    ProfT pt4(4);
    auto col = [&](i64 c) { return top ? (i64)(std::lower_bound(own.ids.begin(), own.ids.end(), c) - own.ids.begin()) : c; };  // class -> column of lp
    const i64 cblank = col(P.blank), cspace = P.trash >= 0 ? col(P.space) : 0, ctrash = P.trash >= 0 ? col(P.trash) : -1;
    const i64 *fold = top ? own.fold.data() : P.fold.data(), *gcol = top ? own.gcol.data() : P.gcol.data();
    std::vector<i64> am(T), rs_(T), re_(T), rid(T), grs(T), gre(T), grid(T), emit(T, -1);
    on_trash_argmax(L.lp.p, T, C, (int)ctrash, (int)cspace, am.data());
    if (half) L.lead = read_lead(L.lp.p, T, C, am.data(), cblank, cspace, ctrash);
    if (half && L.lead < kNearLead && !g_diag) return 2;
    int nf = on_ctc_runs(am.data(), L.lp.p, T, C, fold, P.blank, rs_.data(), re_.data(), rid.data());
    if (top)
        for (int i = 0; i < nf; i++) rid[i] = own.ids[rid[i]];
    L.rid.assign(rid.begin(), rid.begin() + nf);
    L.text = false;
    for (int i = 0; i < nf; i++) {
        emit[rs_[i]] = rid[i];
        if (P.nonws[rid[i]]) L.text = true;
    }
    // accent ambiguity: over the frames whose best class is a letter that has marked forms, the best marked form's
    // log prob minus the best class's (OneOCR.accent_ambiguity)
    // acand: per marked letter, its best margin over the frames whose best class is its letter without marks (kept
    // when above -8); amark: per marked letter read (best class of a frame), its best margin over the letter without
    // marks in either case
    L.amb = -INFINITY;
    L.acand.clear(), L.amark.clear();
    L.rmx.clear(), L.rsm.clear(), L.rsr.clear(), L.rsi.clear();
    if (!P.aoff.empty()) {
        std::map<i64, float> ca, cm;
        for (int t = 0; t < T; t++) {
            i64 a = am[t], s0 = P.aoff[a], s1 = P.aoff[a + 1];
            const float* row = L.lp.p + (size_t)t * C;
            if (s0 != s1) {
                float m = row[P.aids[s0]];
                for (i64 k = s0 + 1; k < s1; k++) m = std::max(m, row[P.aids[k]]);
                L.amb = std::max(L.amb, m - row[a]);
                for (i64 k = s0; k < s1; k++) {
                    float d = row[P.aids[k]] - row[a];
                    if (d > -8.0f) {
                        auto it = ca.find(P.aids[k]);
                        if (it == ca.end()) ca[P.aids[k]] = d; else it->second = std::max(it->second, d);
                    }
                }
            }
            i64 p0 = P.poff[a], p1 = P.poff[a + 1];
            if (p0 != p1) {
                float m = row[P.pids[p0]];
                for (i64 k = p0 + 1; k < p1; k++) m = std::max(m, row[P.pids[k]]);
                float d = row[a] - m;
                auto it = cm.find(a);
                if (it == cm.end()) cm[a] = d; else it->second = std::max(it->second, d);
            }
        }
        L.acand.assign(ca.begin(), ca.end());
        L.amark.assign(cm.begin(), cm.end());
        // run substitution (OneOCR._runsub_pass): per greedy run, its id's best log prob over the run's frames, and
        // per marked form of the run's letter (either case) its best margin over the frame's best class within the run
        L.rmx.resize((size_t)nf);
        for (int i = 0; i < nf; i++) {
            i64 a = rid[i], s0 = P.aoff[a], s1 = P.aoff[a + 1];
            float bv = -INFINITY;
            for (i64 t = rs_[i]; t <= re_[i]; t++) bv = std::max(bv, L.lp.p[(size_t)t * C + a]);
            L.rmx[i] = bv;
            for (i64 k = s0; k < s1; k++) {
                float m = -INFINITY;
                for (i64 t = rs_[i]; t <= re_[i]; t++) {
                    const float* row = L.lp.p + (size_t)t * C;
                    m = std::max(m, row[P.aids[k]] - row[am[t]]);
                }
                if (m > kMarkLo) L.rsr.push_back(i), L.rsi.push_back(P.aids[k]), L.rsm.push_back(m);
            }
        }
    }
    int ng = on_ctc_runs(am.data(), L.lp.p, T, C, gcol, P.gB, grs.data(), gre.data(), grid.data());
    if (top)
        for (int i = 0; i < ng; i++) grid[i] = own.ids[grid[i]];
    std::vector<NWord> words;
    NWord cur;
    for (int j = 0; j < ng; j++) {
        Run r = {P.gcol[grid[j]], grs[j], gre[j], emit[grs[j]]};
        if (r.id < 0) return -1;
        if (P.gsep[r.g]) {
            if (!cur.empty()) words.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(r);
        }
    }
    if (!cur.empty()) words.push_back(cur);
    split_punct(words, P, L.words);
    if (top) n_lattice(P, L, &own);  // (n_features would build it from the whole vocabulary)
    L.acc = true, L.has_mean = false;
    if (L.text && E.reject && P.has_rej && !g_tl_noreject) {
        L.has_mean = true;
        if (L.words.empty()) {
            L.acc = false, L.mean = 0.0f;
        } else {
            {
                ProfT pt(5);
                if (n_features(P, L, L.words, L.wf0, L.wg0) != 0) return -1;
            }
            L.has_wf0 = true;
            ProfT pt(6);
            OrtSess* R = ort_sess(P.rej.get());
            if (!R) return -1;
            float acc = 0.0f;
            i64 tot = 0;
            for (size_t k = 0; k < L.words.size(); k++) {
                float pr;
                if (!word_model(R, L.wf0.data() + 21 * k, pr)) return -1;
                acc = acc + (float)L.wg0[k] * pr;
                tot += L.wg0[k];
            }
            L.mean = acc / (float)tot;
            L.acc = (double)L.mean >= P.rej_thr;
            if (half && std::fabs(L.mean - P.rej_thr) < kNearMean && !g_diag) return 2;
        }
    }
    // The lattice is all the later steps take from the log-probabilities: build it now and drop lp (T x vocabulary
    // floats, tens of MB for a long CJK line) instead of holding every line's recognizer output until the page ends.
    n_lattice(P, L, top ? &own : nullptr);
    L.lp.reset();
    L.read = true;
    return 1;
}

// A line whose result is built needs its crops no more.
static void drop_crops(NLine& L) {
    std::vector<u8>().swap(L.crop);
    std::vector<u8>().swap(L.rcrop);
}

// word_gaps (0x4dfbb0): blank column runs (>= 12 wide) of the crop's adaptive-threshold image
static void word_gaps(const u8* crop, int W, int H, std::vector<std::pair<i64, i64>>& gaps) {
    std::vector<u8> g((size_t)W * H), bw((size_t)W * H);
    cv_rgb2gray(crop, (i64)W * H, g.data());
    cv_adaptive_mean_inv(g.data(), W, H, 61, 10.0, bw.data());
    gaps.clear();
    i64 prev = -1;
    for (int x = 0; x < W; x++) {
        bool blank = true;
        for (int y = 6; y < H - 5 && blank; y++)
            if (bw[(size_t)y * W + x] != bw[(size_t)5 * W + x]) blank = false;
        if (blank) continue;
        if (x - (prev + 1) >= 12) gaps.push_back({prev + 1, x});
        prev = x;
    }
}

static inline i64 cdiv(i64 a, i64 b) {
    i64 q = (a < 0 ? -a : a) / (b < 0 ? -b : b);
    return (a >= 0) == (b > 0) ? q : -q;
}

// word_spans (0x4d2610): crop pixel span [start, end) of each word (frames sorted by first frame)
static void word_spans(const std::vector<std::pair<i64, i64>>& fr, const std::vector<std::pair<i64, i64>>& gaps,
                       i64 T, i64 stride, i64 o44, i64 o48, i64 o4c, std::vector<std::pair<i64, i64>>& sp) {
    const i64 IMAX = 2147483647;
    size_t n = fr.size(), gi = 0;
    sp.clear();
    for (size_t i = 0; i < n; i++) {
        i64 f0 = fr[i].first, f1 = fr[i].second;
        i64 start = std::max(sp.empty() ? (i64)0 : sp.back().second, stride * f0 + o48);
        i64 limit = i == n - 1 ? (T - 1) * stride : stride * fr[i + 1].first - o44 + o48;
        std::pair<i64, i64> cur = {start, std::max(start + stride, std::min(stride * f1 + o4c, limit))};
        if (i > 0) {
            std::pair<i64, i64>& prev = sp.back();
            i64 ebx = 0, r8 = IMAX;
            while (gi < gaps.size() && gaps[gi].first < start) {
                i64 a = gaps[gi].first, b = gaps[gi].second, mid = (a + b) / 2;
                if (prev.second <= mid && mid <= start) {
                    if (r8 == IMAX) r8 = a;
                    ebx = b;
                }
                gi++;
            }
            if (ebx > 0 && r8 < IMAX && r8 > prev.first + stride && ebx < cur.second - stride &&
                cdiv(start - prev.second, ebx - r8) < 3)
                cur.first = ebx, prev.second = r8;
        } else if (gaps.empty() || gaps[0].first > start) {
            cur.first = 0;
        }
        if (i == n - 1 && (gaps.empty() || gaps.back().second < cur.second)) cur.second = stride * T;
        sp.push_back(cur);
    }
}

static void clamp_quads(float* q, int npts, const NLine& L) {
    float lx = (float)L.x0, ly = (float)L.y0, hx = (float)L.x1, hy = (float)L.y1;
    for (int k = 0; k < npts; k++) {
        float x = q[2 * k], y = q[2 * k + 1];
        x = hx > x ? x : hx;
        y = hy > y ? y : hy;
        q[2 * k] = x > lx ? x : lx;
        q[2 * k + 1] = y > ly ? y : ly;
    }
}

// pca_quad (0x5244b0): bounding box of the points along their principal axis, corners floored
static void pca_quad(const float* P, int n, float x0, float y0, float q[8]) {
    double mx = 0.0, my = 0.0;
    for (int i = 0; i < n; i++) mx += (double)P[2 * i], my += (double)P[2 * i + 1];
    mx = mx / n, my = my / n;
    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (int i = 0; i < n; i++) {
        double x = P[2 * i], y = P[2 * i + 1];
        cxx += (x - mx) * (x - mx);
        cxy += (y - my) * (x - mx);
        cyy += (y - my) * (y - my);
    }
    double A[4] = {cxx / n, cxy / n, cxy / n, cyy / n}, Wv[2], V[4];
    cv_eigen2(A, Wv, V);
    float th = (float)(-py_atan2(-V[1], V[0]));
    float s = (float)std::sin((double)th), c = (float)std::cos((double)th), ns = -s;
    float umin = FLT_MAX, vmin = FLT_MAX, umax = -FLT_MAX, vmax = -FLT_MAX;
    for (int i = 0; i < n; i++) {
        float dx = P[2 * i] - x0, dy = P[2 * i + 1] - y0;
        float u = dy * s + dx * c, v = ns * dx + dy * c;
        umin = umin > u ? u : umin;
        umax = u > umax ? u : umax;
        vmin = vmin > v ? v : vmin;
        vmax = v > vmax ? v : vmax;
    }
    float det = c * c - ns * s, a = 0.0f, b = 0.0f, cc = 0.0f;
    if (det != 0) {
        float inv = 1.0f / det;
        a = inv * c, b = inv * ns, cc = s * inv;
    }
    float uv[4][2] = {{umin, vmin}, {umax, vmin}, {umax, vmax}, {umin, vmax}};
    float p[4][2];
    for (int k = 0; k < 4; k++) {
        float u = uv[k][0], v = uv[k][1];
        p[k][0] = (b * v + a * u) + x0;
        p[k][1] = (cc * u + a * v) + y0;
    }
    int sh = (double)th > 0.7853981633974483 ? 2 : 0;
    for (int k = 0; k < 4; k++) {
        q[2 * k] = std::floor(p[(k + sh) % 4][0]);
        q[2 * k + 1] = std::floor(p[(k + sh) % 4][1]);
    }
}

// line_quad: floored polygon end points (four-point lines) or pca_quad, clamped to the line's box
static void line_quad(const NLine& L, float q[8]) {
    int m = L.m;
    if (L.n < 2) {
        const float* e[4] = {&L.up[0], &L.up[2 * m - 2], &L.lo[0], &L.lo[2 * m - 2]};
        for (int k = 0; k < 4; k++) q[2 * k] = std::floor(e[k][0]), q[2 * k + 1] = std::floor(e[k][1]);
    } else {
        std::vector<float> P(L.up);
        P.insert(P.end(), L.lo.begin(), L.lo.end());
        pca_quad(P.data(), 2 * m, (float)L.x0, (float)L.y0, q);
    }
    clamp_quads(q, 4, L);
}

// quad_angle (0x48da90): mean direction of the top and bottom edges in degrees [0, 360)
static double quad_angle(const float* b) {
    float a1 = (float)py_atan2((double)(b[3] - b[1]), (double)(b[2] - b[0]));
    float a2 = (float)py_atan2((double)(b[5] - b[7]), (double)(b[4] - b[6]));
    double s = (double)((a2 + a1) * 0.5f);
    if ((double)std::fabs(a1 - a2) > PI_D) s += PI_D;
    double a = s / PI_D * 180;
    if (a < 0) a += 360;
    return a;
}

static void perm4(float* q, const int* idx) {
    float t[8];
    for (int k = 0; k < 4; k++) t[2 * k] = q[2 * idx[k]], t[2 * k + 1] = q[2 * idx[k] + 1];
    std::memcpy(q, t, sizeof t);
}

// line_result (0x4989b0) from word_confidences on: output words (_split_words; Thai cuts at `bounds`), their
// features and Confidence outputs, spans mapped back to the image, the line box and angle. bidi: (source word,
// UTF-16 offset, count) per logical word. Returns 1, 2 when Thai word bounds are needed, -1 for Python.
static int n_result(NEng& E, NProf& P, NLine& L, int layout, const i64* bounds, int nb, bool has_bounds,
                    const i64* bidi, int nbd, bool has_bidi) {
    (void)E;
    bool has_thai = false, has_cjk = false;
    for (const NWord& w : L.words)
        for (const Run& r : w) has_thai = has_thai || P.thai[r.id], has_cjk = has_cjk || P.cjk[r.id];
    std::vector<NWord> W2;
    if (!has_thai && !has_cjk) {
        W2 = L.words;
    } else {
        if (has_thai && !has_bounds) return 2;
        if (!has_thai) nb = 0;
        i64 pos = 0;
        int bi = 0;
        for (const NWord& w : L.words) {
            NWord cur;
            for (const Run& r : w) {
                bool cj = P.cjk[r.id] != 0;
                if (cj || (nb > 0 && bi < nb && pos == bounds[bi])) {
                    if (!cur.empty()) {
                        W2.push_back(cur);
                        cur.clear();
                        bi++;
                    }
                }
                cur.push_back(r);
                pos++;
                if (cj) {
                    W2.push_back(cur);
                    cur.clear();
                }
            }
            if (!cur.empty()) W2.push_back(cur);
            pos++;
        }
    }
    int nw = (int)W2.size();
    bool same = L.has_wf0 && W2.size() == L.words.size();
    for (int i = 0; same && i < nw; i++) same = W2[i].size() == L.words[i].size();
    std::vector<float> F;
    std::vector<int> G;
    if (same) {
        F = L.wf0, G = L.wg0;
    } else {
        ProfT pt(7);
        if (n_features(P, L, W2, F, G) != 0) return -1;
    }
    std::vector<float> confs(nw, 0.0f);
    L.has_conf = !P.conf.path.empty();
    if (L.has_conf) {
        OrtSess* S = ort_sess(P.conf.get());
        if (!S) return -1;
        ProfT pt(8);
        for (int k = 0; k < nw; k++)
            if (!word_model(S, F.data() + 21 * k, confs[k])) return -1;
    }
    std::vector<std::pair<i64, i64>> frames;
    std::vector<float> oc;
    if (has_bidi) {
        for (int k = 0; k < nbd; k++) {
            i64 j = bidi[3 * k], off = bidi[3 * k + 1], cnt = bidi[3 * k + 2];
            if (j < 0 || j >= nw) return -1;
            const NWord& w = W2[j];
            i64 len = (i64)w.size(), i1 = std::min(off, len - 1), i2 = std::min(std::max(off + cnt - 1, (i64)0), len - 1);
            if (i1 < 0 || i2 < 0) return -1;
            frames.push_back({w[i1].a, w[i2].b});
            oc.push_back(confs[j]);
        }
    } else {
        for (int k = 0; k < nw; k++) frames.push_back({W2[k][0].a, W2[k].back().b}), oc.push_back(confs[k]);
    }
    ProfT pt9(9);
    float q[8];
    line_quad(L, q);
    static const int ROT2[4] = {2, 3, 0, 1}, ROT3[4] = {3, 0, 1, 2};
    if (L.flipped) perm4(q, ROT2);
    if (layout == 2) perm4(q, ROT3);
    int no = (int)frames.size();
    std::vector<float> boxes((size_t)8 * no);
    if (no) {
        i64 Hc = 60, Wc = L.cw;
        std::vector<int> order(no);
        for (int k = 0; k < no; k++) order[k] = k;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return frames[a].first < frames[b].first; });
        std::vector<std::pair<i64, i64>> sf(no), gaps, sp;
        for (int k = 0; k < no; k++) sf[k] = frames[order[k]];
        word_gaps(L.rcrop.empty() ? L.crop.data() : L.rcrop.data(), L.cw, 60, gaps);
        word_spans(sf, gaps, L.T, P.span[0], P.span[1], P.span[2], P.span[3], sp);
        std::vector<float> pts((size_t)8 * no);
        for (int k = 0; k < no; k++) {
            i64 s = sp[k].first, e = sp[k].second;
            float* c = pts.data() + 8 * (size_t)order[k];
            if (L.flipped) {
                c[0] = (float)(Wc - s - 1), c[1] = (float)Hc, c[2] = (float)(Wc - e), c[3] = (float)Hc;
                c[4] = (float)(Wc - e), c[5] = 0.0f, c[6] = (float)(Wc - s - 1), c[7] = 0.0f;
            } else {
                c[0] = (float)s, c[1] = 0.0f, c[2] = (float)e, c[3] = 0.0f;
                c[4] = (float)e, c[5] = (float)Hc, c[6] = (float)s, c[7] = (float)Hc;
            }
        }
        if (L.piece) {
            if (on_piece_map(L.mt.data(), L.mi.data(), L.ntri, L.mx0, L.my0, pts.data(), 4 * no, boxes.data()) != 0)
                return -1;
        } else {
            const float* h = L.A;
            for (int k = 0; k < 4 * no; k++) {
                float x = pts[2 * k], y = pts[2 * k + 1];
                float X = (y * h[1] + x * h[0]) + h[2], Y = (y * h[4] + x * h[3]) + h[5];
                boxes[2 * k] = X + L.mx0;
                boxes[2 * k + 1] = Y + L.my0;
            }
        }
        clamp_quads(boxes.data(), 4 * no, L);
        if (layout == 2)
            for (int k = 0; k < no; k++) perm4(boxes.data() + 8 * k, ROT3);
        double d = std::fabs(quad_angle(q) - quad_angle(boxes.data()));
        if (std::min(d, 360 - d) > 90) perm4(q, ROT2);
    }
    std::memcpy(L.q, q, sizeof q);
    L.angle = (float)quad_angle(q);
    L.boxes.swap(boxes);
    L.oconf.swap(oc);
    L.fconf.swap(confs);
    L.fwgt.swap(G);
    L.fn.clear();
    L.fids.clear();
    for (const NWord& w : W2) {
        L.fn.push_back((int)w.size());
        for (const Run& r : w) L.fids.push_back(r.id);
    }
    L.res = true;
    return 1;
}

// ------------------------------------------------------------------ page API
// Per line records written after every stage: R_* ints, F_* floats (layout below), scores K floats.
enum {
    R_ST, R_SCRIPT, R_CAT, R_STYLE, R_HAS_SCONF, R_CW, R_READ, R_FLIPPED, R_LAYOUT, R_TEXT, R_ACC, R_HAS_MEAN,
    R_RES, R_THAI, R_NRUNS, R_NW0, R_N0IDS, R_NFEAT, R_NOUT, R_NIDS, R_HAS_CONF, R_PROF, R_NI = 24
};
enum { F_HW, F_FLIP, F_SCONF, F_MEAN, F_ANGLE, F_Q, F_NF = F_Q + 8 };

API int on_page_layout(int* ni, int* nf) {
    *ni = R_NI, *nf = F_NF;
    return 0;
}

// li: per line n, m, x0, y0, x1, y1; pts: per line its m upper points then its m lower points (float32 x, y).
API void* on_page_new(int eng, const u8* rgb, int H, int W, int nl, const int* li, const float* pts) {
    NEng* E = eng_get(eng);
    if (!E) return nullptr;
    NPage* pg = new NPage();
    pg->E = E, pg->rgb = rgb, pg->H = H, pg->W = W;
    pg->L.resize(nl);
    const float* p = pts;
    for (int i = 0; i < nl; i++) {
        NLine& L = pg->L[i];
        const int* r = li + 6 * i;
        L.n = r[0], L.m = r[1], L.x0 = r[2], L.y0 = r[3], L.x1 = r[4], L.y1 = r[5];
        L.up.assign(p, p + 2 * L.m);
        L.lo.assign(p + 2 * L.m, p + 4 * L.m);
        p += 4 * L.m;
        if (L.m < 1) L.st = -1;
    }
    return pg;
}

// The page's memory goes back on a thread of its own (freeing many mid-size blocks made on the worker threads
// takes about a millisecond per page); without thread support, here.
API void on_page_free(void* page) {
    NPage* pg = (NPage*)page;
#if defined(__EMSCRIPTEN_PTHREADS__)
    delete pg;  // a thread per page would pile up there (see HelperPool)
    return;
#endif
    try {
        std::thread([pg]() { delete pg; }).detach();
    } catch (...) {
        delete pg;
    }
}

static void put_rec(const NPage& pg, int i, int* rec, float* frec, float* sc) {
    const NLine& L = pg.L[i];
    int* r = rec + (size_t)R_NI * i;
    float* f = frec + (size_t)F_NF * i;
    r[R_ST] = L.st, r[R_SCRIPT] = L.script, r[R_CAT] = L.cat, r[R_STYLE] = L.style, r[R_HAS_SCONF] = L.has_sconf;
    r[R_CW] = L.cw, r[R_READ] = L.read, r[R_FLIPPED] = L.flipped, r[R_LAYOUT] = L.layout, r[R_TEXT] = L.text;
    r[R_ACC] = L.acc, r[R_HAS_MEAN] = L.has_mean, r[R_RES] = L.res, r[R_THAI] = L.thai;
    r[R_NRUNS] = (int)L.rid.size(), r[R_NW0] = (int)L.words.size();
    int n0 = 0;
    for (const NWord& w : L.words) n0 += (int)w.size();
    r[R_N0IDS] = n0;
    r[R_NFEAT] = (int)L.fn.size(), r[R_NOUT] = (int)L.oconf.size(), r[R_NIDS] = (int)L.fids.size();
    r[R_HAS_CONF] = L.has_conf, r[R_PROF] = L.prof;
    f[F_HW] = L.hw, f[F_FLIP] = L.flip, f[F_SCONF] = L.sconf, f[F_MEAN] = L.mean, f[F_ANGLE] = L.angle;
    for (int k = 0; k < 8; k++) f[F_Q + k] = L.q[k];
    if (sc && (int)L.sc.size() == pg.E->K) std::copy(L.sc.begin(), L.sc.end(), sc + (size_t)pg.E->K * i);
}

static int script_prof(NEng& E, int script) {
    std::lock_guard<std::mutex> lk(E.pm);
    return script >= 0 && script < E.K ? E.sprof[script] : -1;
}

// LAT_DIAG=<file> (tools/line_guard.md): every line read on the card is read again on the processor, and both are noted
static void diag_line(NEng& E, NProf& P, NLine& L, bool flipped, bool cjk) {
    static std::mutex mx;
    static FILE* f = std::fopen(std::getenv("LAT_DIAG"), "ab");
    auto ids = [&] { std::vector<i64> v(L.rid); for (auto& w : L.words) { v.push_back(-1); for (auto& r : w) v.push_back(r.id); } return v; };
    auto a = ids();
    float lead = L.lead, mean = L.mean;
    bool acc = L.acc, text = L.text;
    int lay = L.layout;
    LineFeat().v.swap(L.rf.v);
    L.hs.clear();
    n_read(E, P, L, flipped, cjk);
    auto b = ids();
    std::lock_guard<std::mutex> lk(mx);
    std::fprintf(f, "%d %d %.6g 1 %.6g %.6g %.6g %d %d %d %d\n", P.C, L.T, lead, mean, L.mean, P.rej_thr, (int)(a == b), (int)(acc == L.acc && text == L.text), (int)(lay == L.layout), (int)L.acc);
    std::fflush(f);
}

// read (and, when nothing waits for the page, the result) of line i with the given flip and script
// `later`: a line that has to be read again is left for the caller (true)
static bool read_and_result(NEng& E, NLine& L, int script, bool flipped, bool later = false) {
    int pi = script_prof(E, script);
    NProf* P = E.profile(pi);
    if (!P) {
        L.st = -2;
        return false;
    }
    const bool half = !L.rf.v.empty();
    int q = n_read(E, *P, L, flipped, E.scjk[script] != 0);
    if (q == 2) {
        LineFeat().v.swap(L.rf.v);
        L.hs.clear();
        g_reread++;
        if (later) return true;
        q = n_read(E, *P, L, flipped, E.scjk[script] != 0);
    }
    if (q < 0) {
        L.st = -2;
        return false;
    }
    if (half && g_diag) diag_line(E, *P, L, flipped, E.scjk[script] != 0);
    L.prof = pi;
    if (L.text && L.acc && L.layout != 0 && !E.srtl[script]) {
        int q = n_result(E, *P, L, L.layout, nullptr, 0, false, nullptr, 0, false);
        if (q < 0)
            L.st = -3;
        else if (q == 2)
            L.thai = true;
        else
            drop_crops(L);
    }
    return false;
}

// Lat engine: f(line) on every line of idx, its exceptions kept with the line
static void for_lines(NPage& pg, int threads, int n, const int* idx, const std::function<void(NLine&, int)>& f) {
    par_for(n, threads, idx, [&](int i) {
        NLine& L = pg.L[i];
        if (L.st < 0) return;
        FailScope fs(&pg.fail);
        g_tl_intra = 1;
        try {
            f(L, i);
        } catch (const std::exception& e) {
            line_exception(L, e);
        } catch (...) {
            line_exception(L);
        }
    });
}

// Stage 1 with the classifier's CNN on the card: every line's crop, one run for all of them, then the tails. No line is
// read yet: the page's decisions (flip votes, scripts) need the classifier alone, so stage 2 reads all lines, once.
static void classify_page(NPage& pg, NEng& E, int threads, const int* order) {
    int n = (int)pg.L.size();
    for_lines(pg, threads, n, order, [&](NLine& L, int) {
        ProfT pt(0);
        int c = L.n < 2 ? n_rectify_rect(pg, L) : n_rectify_poly(pg, L);
        if (c <= 0) return (void)(L.st = -1);
        if (L.cw < 16) {
            L.gin.resize((size_t)16 * 60 * 3);
            cv_resize_u8(L.crop.data(), L.cw, 60, 3, L.gin.data(), 16, 60);
        }
    });
    std::vector<LineImg> in;
    std::vector<LineFeat*> out;
    for (NLine& L : pg.L)
        if (L.st >= 0) in.push_back(L.gin.empty() ? LineImg{L.crop.data(), L.cw} : LineImg{L.gin.data(), 16}), out.push_back(&L.cf);
    if (!in.empty()) g_lines_hook(E.cls.net, in, out);
    for_lines(pg, threads, n, order, [&](NLine& L, int) {
        std::vector<u8>().swap(L.gin);
        L.st = n_classify(E, L) < 0 ? -1 : 1;
    });
}

// The CJK lines' output layer on the card: hq -> hs for lines whose recurrent layers have run
static void read_heads(NPage& pg, NEng& E, int n, const int* idx, const std::vector<int>& pos, const int* script) {
    std::map<NProf*, std::vector<HeadRows>> jobs;
    for (int k = 0; k < n; k++) {
        NLine& L = pg.L[idx[k]];
        if (!L.hq.empty()) jobs[E.profile(script_prof(E, script[pos[idx[k]]]))].push_back({L.hq.data(), L.T, &L.hs});
    }
    for (auto& j : jobs) {
        const NProf& P = *j.first;
        const NLine* L0 = nullptr;
        for (int k = 0; k < n && !L0; k++)
            if (pg.L[idx[k]].hq.data() == j.second[0].q) L0 = &pg.L[idx[k]];
        // (the floor lies a little under the decoder's own limit, which it applies itself)
        if (!g_head_hook(P.chr.net, (int)(L0->hq.size() / L0->T), P.C, P.RAW - 0.01f, j.second))
            for (auto& r : j.second) r.out->clear();
    }
    for (int k = 0; k < n; k++) std::vector<u8>().swap(pg.L[idx[k]].hq);
}

// A CJK line up to the output layer's input, and its direction
static void read_front(NEng& E, NProf& P, NLine& L) {
    const u8* cr = L.rcrop.empty() ? L.crop.data() : L.rcrop.data();
    if (!line_direction(E, L, cr)) return;
    L.lay_done = true;
    int width = (L.cw / P.stride + 1) * P.stride;
    std::vector<u8> rs((size_t)width * 60 * 3);
    std::vector<float> x;
    cv_resize_u8(cr, L.cw, 60, 3, rs.data(), width, 60);
    chw_u8(rs.data(), 60, width, x);
    std::vector<OrtIn> ins = {{"data", x.data(), x.size() * 4, {1, 3, 60, width}, 1}};
    std::vector<OrtOutT> outs;
    OrtSess* S = ort_sess(P.chr.front->get());
    ProfT pt(3);
    if (!S || !ort_run(S, ins, outs, 0) || outs.empty() || outs[0].shape.size() != 3 || outs[0].shape[0] < 1) return;
    const u8* q = (const u8*)outs[0].p;  // (a uint8 output, kept in ONNX Runtime's buffer)
    L.T = (int)outs[0].shape[0];
    L.hq.assign(q, q + outs[0].n);
}

// Before stage 2: the card's part of the lines about to be read. The Latin lines' CNN runs there while the processor
// takes the CJK lines up to their output layer, which then follows.
static void read_features(NPage& pg, NEng& E, int threads, int n, const int* idx, const std::vector<int>& pos, const u8* flipped, const int* script) {
    struct Job { std::vector<LineImg> in; std::vector<LineFeat*> out; };
    std::map<int, Job> jobs;
    std::mutex mx;
    std::vector<int> cjk;
    for_lines(pg, threads, n, idx, [&](NLine& L, int i) {
        int k = pos[i];
        NProf* P = E.profile(script_prof(E, script[k]));
        if (!P || P->stride <= 0) return;
        if (!P->chr.cnn() && !(P->chr.head() && P->aoff.empty())) return;
        if (flipped[k])
            rotate180(L.crop.data(), L.cw, 60, L.rcrop);
        else
            std::vector<u8>().swap(L.rcrop);
        if (!P->chr.cnn()) {
            std::lock_guard<std::mutex> lk(mx);
            return cjk.push_back(i);
        }
        int width = (L.cw / P->stride + 1) * P->stride;
        L.gin.resize((size_t)width * 60 * 3);
        cv_resize_u8(L.rcrop.empty() ? L.crop.data() : L.rcrop.data(), L.cw, 60, 3, L.gin.data(), width, 60);
        std::lock_guard<std::mutex> lk(mx);
        jobs[P->chr.net].in.push_back({L.gin.data(), width}), jobs[P->chr.net].out.push_back(&L.rf);
    });
    auto card = [&] { for (auto& j : jobs) g_lines_hook(j.first, j.second.in, j.second.out); };
    if (cjk.empty()) {
        card();
    } else {
        std::thread side;
        if (!jobs.empty()) side = std::thread(card);
        std::sort(cjk.begin(), cjk.end(), [&](int a, int b) { return pg.L[a].cw > pg.L[b].cw; });
        for_lines(pg, threads, (int)cjk.size(), cjk.data(), [&](NLine& L, int i) { read_front(E, *E.profile(script_prof(E, script[pos[i]])), L); });
        read_heads(pg, E, n, idx, pos, script);
        if (side.joinable()) side.join();
    }
    for (int k = 0; k < n; k++) std::vector<u8>().swap(pg.L[idx[k]].gin);
}

// Stage 1 for every line (order: biggest first): crop, classify; a line whose script is decided and whose flip
// state is confident is read at once (line_task), with its result unless it waits for the page.
API int on_page_run1(void* page, int threads, const int* order, int* rec, float* frec, float* sc) {
    NPage& pg = *(NPage*)page;
    NEng& E = *pg.E;
    if (g_lines_hook && E.cls.cnn()) {
        classify_page(pg, E, threads, order);
        for (size_t i = 0; i < pg.L.size(); i++) put_rec(pg, (int)i, rec, frec, sc);
        return 0;
    }
    int intra = line_threads((int)pg.L.size(), threads);
    par_for((int)pg.L.size(), threads, order, [&](int i) {
        NLine& L = pg.L[i];
        if (L.st < 0) return;
        FailScope fs(&pg.fail);
        g_tl_intra = intra;
        try {
            int c;
            {
                ProfT pt(0);
                c = L.n < 2 ? n_rectify_rect(pg, L) : n_rectify_poly(pg, L);
            }
            if (c <= 0 || n_classify(E, L) < 0) {
                L.st = -1;
                return;
            }
            L.st = 1;
            if (L.script <= 0) return;  // NonText is dropped, Unknown waits for the page's script counts
            float f = L.flip;
            if (!(f <= E.flip_lo || f > E.flip_hi)) return;
            if (E.profile(script_prof(E, L.script)) == nullptr) return;  // profile not registered yet: read later
            read_and_result(E, L, L.script, f <= E.flip_lo);
        } catch (const std::exception& e) {
            line_exception(L, e);
        } catch (...) {
            line_exception(L);
        }
    });
    g_tl_intra = 1;
    for (size_t i = 0; i < pg.L.size(); i++) put_rec(pg, (int)i, rec, frec, sc);
    return 0;
}

// Stage 2: read lines idx[k] (in this order of priority) with flip flipped[k] and script script[k].
API int on_page_run2(void* page, int threads, int n, const int* idx, const u8* flipped, const int* script, int* rec,
                     float* frec) {
    NPage& pg = *(NPage*)page;
    NEng& E = *pg.E;
    std::vector<int> pos(pg.L.size(), -1);
    for (int k = 0; k < n; k++) {
        if (idx[k] < 0 || idx[k] >= (int)pg.L.size()) return -1;
        pos[idx[k]] = k;
    }
    int intra = line_threads(n, threads);
    std::vector<int> again;
    std::mutex again_mx;
    if (g_lines_hook && E.cls.cnn()) read_features(pg, E, threads, n, idx, pos, flipped, script), intra = 1;
    par_for(n, threads, idx, [&](int i) {
        NLine& L = pg.L[i];
        int k = pos[i];
        if (L.st < 0) return;
        FailScope fs(&pg.fail);
        g_tl_intra = intra;
        try {
            if (read_and_result(E, L, script[k], flipped[k] != 0, true)) {
                std::lock_guard<std::mutex> lk(again_mx);
                again.push_back(i);
            }
        } catch (const std::exception& e) {
            line_exception(L, e);
        } catch (...) {
            line_exception(L);
        }
    });
    // The lines to read again: a long one would keep a single thread busy long after the rest, so those go first, one
    // by one on several threads each; then the short ones side by side.
    std::sort(again.begin(), again.end(), [&](int a, int b) { return pg.L[a].cw > pg.L[b].cw; });
    size_t wide = 0;
    while (wide < again.size() && threads > 1 && pg.L[again[wide]].cw > 600) wide++;
    for (int pass = 0; pass < 2; pass++) {
        const int m = pass ? (int)(again.size() - wide) : (int)wide;
        par_for(m, pass ? threads : 1, again.data() + (pass ? wide : 0), [&](int i) {
            NLine& L = pg.L[i];
            FailScope fs(&pg.fail);
            g_tl_intra = pass ? 1 : std::min(6, threads);
            try {
                read_and_result(E, L, script[pos[i]], flipped[pos[i]] != 0);
            } catch (const std::exception& e) {
                line_exception(L, e);
            } catch (...) {
                line_exception(L);
            }
        });
    }
    g_tl_intra = 1;
    for (int k = 0; k < n; k++) put_rec(pg, idx[k], rec, frec, nullptr);
    return 0;
}

// Stage 3: results of lines idx[k] with layout[k]; flags bit 0: Thai bounds bounds[boff[k]:boff[k+1]] given,
// bit 1: bidi triples bidi[3 * doff[k] : 3 * doff[k+1]] given.
API int on_page_run3(void* page, int threads, int n, const int* idx, const int* layout, const int* flags,
                     const i64* boff, const i64* bounds, const i64* doff, const i64* bidi, int* rec, float* frec) {
    NPage& pg = *(NPage*)page;
    NEng& E = *pg.E;
    std::vector<int> pos(pg.L.size(), -1);
    for (int k = 0; k < n; k++) {
        if (idx[k] < 0 || idx[k] >= (int)pg.L.size()) return -1;
        pos[idx[k]] = k;
    }
    int intra = line_threads(n, threads);
    par_for(n, threads, idx, [&](int i) {
        NLine& L = pg.L[i];
        int k = pos[i];
        if (L.st < 0 || !L.read) return;
        FailScope fs(&pg.fail);
        g_tl_intra = intra;
        try {
            NProf* P = E.profile(L.prof);
            if (!P) {
                L.st = -3;
                return;
            }
            L.layout = layout[k];
            int q = n_result(E, *P, L, layout[k], bounds + boff[k], (int)(boff[k + 1] - boff[k]), (flags[k] & 1) != 0,
                             bidi + 3 * doff[k], (int)(doff[k + 1] - doff[k]), (flags[k] & 2) != 0);
            if (q != 1)
                L.st = -3;
            else
                drop_crops(L);
        } catch (const std::exception& e) {
            line_exception(L, e);
        } catch (...) {
            line_exception(L);
        }
    });
    g_tl_intra = 1;
    for (int k = 0; k < n; k++) put_rec(pg, idx[k], rec, frec, nullptr);
    return 0;
}

// Text data of lines idx[k], concatenated: the greedy runs' raw ids, the decoder's words (ids, lengths).
API int on_page_text(void* page, int n, const int* idx, i64* rid, i64* wids, int* wlen) {
    NPage& pg = *(NPage*)page;
    for (int k = 0; k < n; k++) {
        const NLine& L = pg.L[idx[k]];
        rid = std::copy(L.rid.begin(), L.rid.end(), rid);
        for (const NWord& w : L.words) {
            *wlen++ = (int)w.size();
            for (const Run& r : w) *wids++ = r.id;
        }
    }
    return 0;
}

// Results of lines idx[k], concatenated: output word boxes (8 floats) and confidences; per feature word its
// confidence, rejection weight, number of characters and their raw ids.
API int on_page_res(void* page, int n, const int* idx, float* boxes, float* oconf, float* fconf, int* fwgt, int* fn,
                    i64* fids) {
    NPage& pg = *(NPage*)page;
    for (int k = 0; k < n; k++) {
        const NLine& L = pg.L[idx[k]];
        boxes = std::copy(L.boxes.begin(), L.boxes.end(), boxes);
        oconf = std::copy(L.oconf.begin(), L.oconf.end(), oconf);
        fconf = std::copy(L.fconf.begin(), L.fconf.end(), fconf);
        fwgt = std::copy(L.fwgt.begin(), L.fwgt.end(), fwgt);
        fn = std::copy(L.fn.begin(), L.fn.end(), fn);
        fids = std::copy(L.fids.begin(), L.fids.end(), fids);
    }
    return 0;
}

// Accent ambiguity of lines idx[k] (-inf: no letter with marked forms, or no accent map) and their acand pairs,
// concatenated (ncand[k] per line; capacity cap).
API int on_page_amb(void* page, int n, const int* idx, float* out, int* ncand, i64* ids, float* m, i64 cap) {
    NPage& pg = *(NPage*)page;
    i64 used = 0;
    for (int k = 0; k < n; k++) {
        if (idx[k] < 0 || idx[k] >= (int)pg.L.size()) return -1;
        out[k] = pg.L[idx[k]].amb;
        if (put_pairs(pg.L[idx[k]].acand, ncand + k, ids, m, used, cap)) return -2;
    }
    return 0;
}

// Improved mode: the greedy runs of lines idx[k] as ids (rid) with their ids' best log probs over the run (rmx),
// nrun[k] per line (-1: not read with an accent map), concatenated (capacity cap); and the line's (run, marked form,
// margin) candidates from n_read, ncand[k] per line, concatenated in crun / cid / cm (capacity cap2).
API int on_page_runsub(void* page, int n, const int* idx, int* nrun, i64* rid, float* rmx, i64 cap, int* ncand,
                       int* crun, i64* cid, float* cm, i64 cap2) {
    NPage& pg = *(NPage*)page;
    i64 used = 0, used2 = 0;
    for (int k = 0; k < n; k++) {
        if (idx[k] < 0 || idx[k] >= (int)pg.L.size()) return -1;
        const NLine& L = pg.L[idx[k]];
        nrun[k] = -1, ncand[k] = 0;
        if (!L.read || L.rmx.size() != L.rid.size()) continue;
        if (used + (i64)L.rid.size() > cap || used2 + (i64)L.rsr.size() > cap2) return -2;
        std::copy(L.rid.begin(), L.rid.end(), rid + used);
        std::copy(L.rmx.begin(), L.rmx.end(), rmx + used);
        nrun[k] = (int)L.rid.size();
        used += nrun[k];
        for (size_t j = 0; j < L.rsr.size(); j++, used2++)
            crun[used2] = (int)L.rsr[j], cid[used2] = L.rsi[j], cm[used2] = L.rsm[j];
        ncand[k] = (int)L.rsr.size();
    }
    return 0;
}

// Improved mode: read lines idx[k] again from other crops (60 x cw[k] x 3, concatenated in crops) with the line's
// profile, on single-threaded sessions in parallel (the sessions the page already has). Per line: acc[k] (1 when the
// rejection model accepts the reading), nrid[k] (number of greedy run ids, -1 on failure) and the ids, concatenated
// in rid (capacity cap). The lines themselves are left as they are.
API int on_page_reread(void* page, int threads, int n, const int* idx, const u8* crops, const int* cw, i64* rid,
                       i64 cap, int* nrid, int* acc, int* nmark, i64* mids, float* mm, i64 cap2) {
    NPage& pg = *(NPage*)page;
    NEng& E = *pg.E;
    std::vector<i64> off((size_t)n + 1, 0);
    for (int k = 0; k < n; k++) {
        if (idx[k] < 0 || idx[k] >= (int)pg.L.size() || cw[k] < 1) return -1;
        off[k + 1] = off[k] + (i64)60 * cw[k] * 3;
    }
    std::vector<NLine> R((size_t)n);
    std::vector<int> ks((size_t)n);
    for (int k = 0; k < n; k++) ks[k] = k;
    int intra = line_threads(n, threads);  // a page has few lines to re-read: they take more intra-op threads
    par_for(n, threads, ks.data(), [&](int k) {
        NLine& L = R[k];
        nrid[k] = -1, acc[k] = 0;
        NProf* P = E.profile(pg.L[idx[k]].prof);
        if (!P) return;
        FailScope fs(&pg.fail);
        g_tl_intra = intra;
        try {
            L.crop.assign(crops + off[k], crops + off[k + 1]);
            L.cw = cw[k];
            if (n_read(E, *P, L, false, false) < 0) return;
        } catch (const std::exception& e) {
            page_fail(e.what());
            return;
        } catch (...) {
            page_fail("unknown exception");
            return;
        }
        nrid[k] = (int)L.rid.size();
        acc[k] = L.text && L.acc ? 1 : 0;
    });
    g_tl_intra = 1;
    i64 used = 0, used2 = 0;
    for (int k = 0; k < n; k++) {
        nmark[k] = 0;
        if (nrid[k] < 0) continue;
        if (used + nrid[k] > cap) return -2;
        std::copy(R[k].rid.begin(), R[k].rid.end(), rid + used);
        used += nrid[k];
        if (put_pairs(R[k].amark, nmark + k, mids, mm, used2, cap2)) return -2;
    }
    return 0;
}

// Failures of the page's line work so far (see PageFail) and the first one's message (valid until on_page_free).
API int on_page_failed(void* page, const char** msg) {
    NPage& pg = *(NPage*)page;
    int n = pg.fail.n.load();
    if (msg) {
        std::lock_guard<std::mutex> lk(pg.fail.mx);
        *msg = pg.fail.msg.c_str();
    }
    return n;
}

// Test entry: the crop (60 x cw x 3) and mapper of line i after stage 1 (rcrop with read != 0).
API int on_page_crop(void* page, int i, int read, u8* out, float* A) {
    NPage& pg = *(NPage*)page;
    const NLine& L = pg.L[i];
    const std::vector<u8>& c = read && !L.rcrop.empty() ? L.rcrop : L.crop;
    std::copy(c.begin(), c.end(), out);
    std::copy(L.A, L.A + 6, A);
    return L.cw;
}
