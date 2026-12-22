// Text removal: the C++ port of KoharuLamaInpaintEngine.ts + lamaTiles.ts (YOLO26s layout: the mask is made of the OCR
// line polygons). Same steps and constants: closed line mask, flat fill of uniform balloons, then AOT tiles, or LaMa
// for a thick hole on a textured background. Part of engine.cpp.

static const int TILE = 512, RING = 12;
static int TILE_CONTEXT = std::getenv("LAT_CTX") ? std::atoi(std::getenv("LAT_CTX")) : 64;  // the web engine: 128; 64 looks the same and is a third faster
static const double HYBRID_TEX = 21, HYBRID_THICK = 20;

typedef std::vector<std::pair<double, double>> Poly;
struct Box { int l, t, r, b; };
struct Stamp { Box b; std::vector<u8> px; };
struct Tile { std::vector<int> comps; Box core, crop; };
struct Patch { Box b; };

static void dt1d(const float* f, int n, float* d, int* v, float* z) {  // squared distance transform (integers, exact in float32)
    const float INF = 1e20f;
    int k = 0;
    v[0] = 0, z[0] = -INF, z[1] = INF;
    for (int q = 1; q < n; q++) {
        double s;
        for (;;) {
            s = (((double)f[q] + (double)q * q) - ((double)f[v[k]] + (double)v[k] * v[k])) / (2.0 * q - 2.0 * v[k]);
            if (s <= z[k] && k > 0) k--; else break;
        }
        if (s <= z[k]) { v[0] = q, z[0] = -INF, z[1] = INF, k = 0; continue; }
        k++, v[k] = q, z[k] = (float)s, z[k + 1] = INF;
    }
    k = 0;
    for (int q = 0; q < n; q++) {
        while (z[k + 1] < q) k++;
        float dq = (float)(q - v[k]);
        d[q] = dq * dq + f[v[k]];
    }
}

// Squared distance from every pixel to the nearest one whose mask value is `target`
static std::vector<float> sqdist(const std::vector<u8>& m, int w, int h, u8 target) {
    const float FARAWAY = 1e12f;
    std::vector<float> out((size_t)w * h);
    // columns: the distance to the nearest target pixel of the column, by two sweeps (row-major, vectorizable)
    for (int x = 0; x < w; x++) out[x] = m[x] == target ? 0.f : 1e6f;
    for (int y = 1; y < h; y++)
        for (int x = 0; x < w; x++) out[(size_t)y * w + x] = m[(size_t)y * w + x] == target ? 0.f : out[(size_t)(y - 1) * w + x] + 1.f;
    for (int y = h - 2; y >= 0; y--)
        for (int x = 0; x < w; x++) out[(size_t)y * w + x] = std::min(out[(size_t)y * w + x], out[(size_t)(y + 1) * w + x] + 1.f);
    for (auto& v : out) v = v >= 1e6f ? FARAWAY : v * v;
    std::vector<float> f(w), d(w), z(w + 1);
    std::vector<int> v(w);
    for (int y = 0; y < h; y++) {
        float* r = &out[(size_t)y * w];
        std::copy(r, r + w, f.begin());
        dt1d(f.data(), w, d.data(), v.data(), z.data());
        std::copy(d.begin(), d.end(), r);
    }
    return out;
}

static std::vector<u8> dilate(const std::vector<u8>& m, int w, int h, int r) {
    auto d = sqdist(m, w, h, 1);
    std::vector<u8> o(m.size());
    for (size_t i = 0; i < o.size(); i++) o[i] = d[i] <= (float)(r * r);
    return o;
}

static std::vector<u8> erode(const std::vector<u8>& m, int w, int h, int r) {
    auto d = sqdist(m, w, h, 0);
    std::vector<u8> o(m.size());
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            int e = std::min(std::min(x + 1, y + 1), std::min(w - x, h - y));
            o[i] = m[i] && d[i] > (float)(r * r) && e > r;
        }
    return o;
}

static Box expand(const Box& b, int r, int w, int h) {
    return {std::max(0, b.l - r), std::max(0, b.t - r), std::min(w, b.r + r), std::min(h, b.b + r)};
}
static bool touch(const Box& a, const Box& b) { return a.l <= b.r && b.l <= a.r && a.t <= b.b && b.t <= a.b; }
static Box uni(const Box& a, const Box& b) { return {std::min(a.l, b.l), std::min(a.t, b.t), std::max(a.r, b.r), std::max(a.b, b.b)}; }

static bool stamp_poly(const Poly& p, int W, int H, Stamp& s) {
    if (p.size() < 3) return false;
    double x0 = 1e18, y0 = 1e18, x1 = -1e18, y1 = -1e18;
    for (auto& q : p) x0 = std::min(x0, q.first), x1 = std::max(x1, q.first), y0 = std::min(y0, q.second), y1 = std::max(y1, q.second);
    s.b = {std::max(0, (int)std::floor(x0)), std::max(0, (int)std::floor(y0)), std::min(W, (int)std::ceil(x1) + 1), std::min(H, (int)std::ceil(y1) + 1)};
    int w = s.b.r - s.b.l, h = s.b.b - s.b.t;
    if (w <= 0 || h <= 0) return false;
    s.px.assign((size_t)w * h, 0);
    std::vector<double> xs;
    for (int y = 0; y < h; y++) {
        double py = y + 0.5;
        xs.clear();
        for (size_t i = 0, j = p.size() - 1; i < p.size(); j = i++) {
            double ax = p[i].first - s.b.l, ay = p[i].second - s.b.t, bx = p[j].first - s.b.l, by = p[j].second - s.b.t;
            if ((ay > py) != (by > py)) xs.push_back((bx - ax) * (py - ay) / (by - ay) + ax);
        }
        std::sort(xs.begin(), xs.end());
        for (size_t k = 0; k + 1 < xs.size(); k += 2)
            for (int x = std::max(0, (int)std::ceil(xs[k] - 0.5)), e = std::min(w - 1, (int)std::floor(xs[k + 1] - 0.5)); x <= e; x++)
                s.px[(size_t)y * w + x] = 1;
    }
    return true;
}

template <class F> static void parallel(size_t n, F f) {
    size_t t = std::min<size_t>(n, 6);
    if (t <= 1) {
        for (size_t i = 0; i < n; i++) f(i);
        return;
    }
    std::atomic<size_t> at{0};
    std::vector<std::thread> th;
    auto run = [&] { for (size_t i; (i = at++) < n;) f(i); };
    for (size_t k = 1; k < t; k++) th.emplace_back(run);
    run();
    for (auto& x : th) x.join();
}

// closedTextMask: per group of nearby lines, stamp, dilate(r), close(r); `groups` receives the groups' page windows
static std::vector<u8> closed_mask(const std::vector<Stamp>& st, int W, int H, int r, std::vector<Box>& groups) {
    std::vector<u8> out((size_t)W * H, 0);
    std::vector<int> par(st.size());
    for (size_t i = 0; i < par.size(); i++) par[i] = (int)i;
    std::function<int(int)> find = [&](int i) { return par[i] == i ? i : par[i] = find(par[i]); };
    for (size_t i = 0; i < st.size(); i++)
        for (size_t j = i + 1; j < st.size(); j++)
            if (touch(expand(st[i].b, 2 * r, W, H), expand(st[j].b, 2 * r, W, H))) par[find((int)i)] = find((int)j);
    std::map<int, std::vector<int>> g;
    for (size_t i = 0; i < st.size(); i++) g[find((int)i)].push_back((int)i);
    std::vector<std::vector<int>> mem;
    for (auto& kv : g) mem.push_back(kv.second);
    std::vector<std::vector<u8>> loc(mem.size());
    groups.assign(mem.size(), Box{0, 0, 0, 0});
    parallel(mem.size(), [&](size_t k) {
        Box b = st[mem[k][0]].b;
        for (int m : mem[k]) b = uni(b, st[m].b);
        b = expand(b, 3 * r, W, H);
        groups[k] = b;
        int w = b.r - b.l, h = b.b - b.t;
        if (w <= 0 || h <= 0) return;
        std::vector<u8> l((size_t)w * h, 0);
        for (int m : mem[k]) {
            const Stamp& s = st[m];
            int sw = s.b.r - s.b.l;
            for (int y = s.b.t; y < s.b.b; y++)
                for (int x = s.b.l; x < s.b.r; x++)
                    if (s.px[(size_t)(y - s.b.t) * sw + (x - s.b.l)]) l[(size_t)(y - b.t) * w + (x - b.l)] = 1;
        }
        l = dilate(l, w, h, r);
        loc[k] = erode(dilate(l, w, h, r), w, h, r);
    });
    for (size_t k = 0; k < mem.size(); k++) {
        const Box& b = groups[k];
        int w = b.r - b.l;
        for (int y = b.t; y < b.b && !loc[k].empty(); y++)
            for (int x = b.l; x < b.r; x++)
                if (loc[k][(size_t)(y - b.t) * w + (x - b.l)]) out[(size_t)y * W + x] = 1;
    }
    return out;
}

// fillUniformBubbles: a balloon whose interior (no text, 3 px inside the outline) is one colour is filled with it
static int fill_uniform(std::vector<u8>& rgb, int W, int H, std::vector<u8>& pending, const std::vector<u8>& text, const Layout& L) {
    struct Fill { bool ok = false; int med[3]; std::vector<int> at; };
    std::vector<int> bub;
    for (size_t i = 0; i < L.dets.size(); i++) if (L.dets[i].label == 2) bub.push_back((int)i);
    int filled = 0;
    auto measure = [&](int di, Fill& F) {
        const LayoutDet& d = L.dets[di];
        int x0 = std::max(0, (int)std::floor(d.x - 2)), y0 = std::max(0, (int)std::floor(d.y - 2));
        int x1 = std::min(W, (int)std::ceil(d.x + d.w + 2)), y1 = std::min(H, (int)std::ceil(d.y + d.h + 2));
        int w = x1 - x0, h = y1 - y0;
        if (w <= 0 || h <= 0) return;
        bool any = false;
        for (int y = y0; y < y1 && !any; y++) any = std::memchr(&pending[(size_t)y * W + x0], 1, w) != nullptr;
        if (!any) return;
        std::vector<u8> in;
        raster_mask(L, di, x0, y0, w, h, in);
        auto edge = sqdist(in, w, h, 0);
        std::vector<int> hist[3] = {std::vector<int>(256), std::vector<int>(256), std::vector<int>(256)};
        int n = 0;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                size_t li = (size_t)y * w + x;
                if (!in[li]) continue;
                int pi = (y + y0) * W + x + x0;
                if (pending[pi]) {
                    if (text[pi]) F.at.push_back(pi);
                    continue;
                }
                if (edge[li] < 9) continue;
                for (int c = 0; c < 3; c++) hist[c][rgb[(size_t)pi * 3 + c]]++;
                n++;
            }
        if (F.at.empty() || n < 16) return;
        double dev[3];
        for (int c = 0; c < 3; c++) {
            auto kth = [&](int k) { int s = 0; for (int v = 0; v < 256; v++) if ((s += hist[c][v]) > k) return v; return 255; };
            F.med[c] = n % 2 ? kth(n / 2) : (kth(n / 2 - 1) + kth(n / 2)) / 2;
            double s = 0;
            for (int v = 0; v < 256; v++) s += (double)hist[c][v] * (v - F.med[c]) * (v - F.med[c]);
            dev[c] = std::sqrt(s / n);
        }
        double mean = (dev[0] + dev[1] + dev[2]) / 3, sp = 0;
        for (double v : dev) sp += (v - mean) * (v - mean);
        double thr = std::sqrt(sp / 3) > 1 ? 7 : 10;
        F.ok = std::max(std::max(dev[0], dev[1]), dev[2]) < thr;
    };
    // Balloons are measured in parallel on the page as it is; two overlapping balloons with pending text in common
    // are rare, and then the later one simply finds the pixels filled (checked below).
    std::vector<Fill> F(bub.size());
    parallel(bub.size(), [&](size_t k) { measure(bub[k], F[k]); });
    for (auto& f : F) {
        if (!f.ok) continue;
        bool did = false;
        for (int pi : f.at)
            if (pending[pi]) {
                for (int c = 0; c < 3; c++) rgb[(size_t)pi * 3 + c] = (u8)f.med[c];
                pending[pi] = 0, did = true;
            }
        filled += did;
    }
    return filled;
}

static int area(const Box& b) { return (b.r - b.l) * (b.b - b.t); }

static std::vector<Tile> make_tiles(const std::vector<u8>& m, int W, int H, std::vector<int>& lab) {
    lab.assign((size_t)W * H, 0);
    std::vector<Box> cb(1);
    std::vector<int> st;
    for (int s = 0; s < W * H; s++) {
        if (!m[s] || lab[s]) continue;
        int id = (int)cb.size();
        lab[s] = id, st.push_back(s);
        Box b = {W, H, 0, 0};
        while (!st.empty()) {
            int i = st.back(), x = i % W, y = i / W;
            st.pop_back();
            b = uni(b, {x, y, x + 1, y + 1});
            for (int ny = std::max(0, y - 1); ny <= std::min(H - 1, y + 1); ny++)
                for (int nx = std::max(0, x - 1); nx <= std::min(W - 1, x + 1); nx++) {
                    int j = ny * W + nx;
                    if (m[j] && !lab[j]) lab[j] = id, st.push_back(j);
                }
        }
        cb.push_back(b);
    }
    std::vector<Tile> T, S;
    for (int id = 1; id < (int)cb.size(); id++) {
        const Box& c = cb[id];
        if (c.r - c.l <= TILE && c.b - c.t <= TILE) {
            int best = -1, grow = 0;
            Box bb{};
            for (size_t k = 0; k < T.size(); k++) {
                Box u = uni(T[k].core, c);
                if (u.r - u.l <= TILE && u.b - u.t <= TILE) {
                    int g = area(u) - area(T[k].core);
                    if (best < 0 || g < grow) best = (int)k, grow = g, bb = u;
                }
            }
            if (best >= 0)
                T[best].comps.push_back(id), T[best].core = bb, T[best].crop = expand(bb, TILE_CONTEXT, W, H);
            else
                T.push_back({{id}, c, expand(c, TILE_CONTEXT, W, H)});
            continue;
        }
        for (int t = c.t; t < c.b; t = std::min(t + TILE, c.b))
            for (int l = c.l; l < c.r; l = std::min(l + TILE, c.r)) {
                int b2 = std::min(t + TILE, c.b), r2 = std::min(l + TILE, c.r);
                Box o = {r2, b2, 0, 0};
                for (int y = t; y < b2; y++)
                    for (int x = l; x < r2; x++)
                        if (lab[y * W + x] == id) o = uni(o, {x, y, x + 1, y + 1});
                if (o.r > o.l && o.b > o.t) S.push_back({{id}, {l, t, r2, b2}, expand(o, TILE_CONTEXT, W, H)});
            }
    }
    T.insert(T.end(), S.begin(), S.end());
    std::sort(T.begin(), T.end(), [](const Tile& a, const Tile& b) {
        return std::tie(a.core.t, a.core.l, a.core.b, a.core.r) < std::tie(b.core.t, b.core.l, b.core.b, b.core.r);
    });
    return T;
}

// Chamfer 3-4 distance inside a set (thirds of a pixel)
static std::vector<uint16_t> chamfer(const std::vector<u8>& in, int w, int h) {
    std::vector<uint16_t> d((size_t)w * h, 0);
    auto mn = [](int& v, int u) { if (u < v) v = u; };
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int o = y * w + x, v = 60000;
            if (!in[o]) continue;
            if (x) mn(v, d[o - 1] + 3);
            if (y) {
                mn(v, d[o - w] + 3);
                if (x) mn(v, d[o - w - 1] + 4);
                if (x + 1 < w) mn(v, d[o - w + 1] + 4);
            }
            d[o] = (uint16_t)v;
        }
    for (int y = h - 1; y >= 0; y--)
        for (int x = w - 1; x >= 0; x--) {
            int o = y * w + x;
            if (!in[o]) continue;
            int v = d[o];
            if (x + 1 < w) mn(v, d[o + 1] + 3);
            if (y + 1 < h) {
                mn(v, d[o + w] + 3);
                if (x + 1 < w) mn(v, d[o + w + 1] + 4);
                if (x) mn(v, d[o + w - 1] + 4);
            }
            d[o] = (uint16_t)v;
        }
    return d;
}

static void tile_stats(const std::vector<u8>& rgb, const std::vector<u8>& pending, int W, const Tile& t, double& tex, double& thick) {
    int w = t.crop.r - t.crop.l, h = t.crop.b - t.crop.t;
    std::vector<u8> hole((size_t)w * h), open((size_t)w * h);
    std::vector<float> lum((size_t)w * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            size_t pi = (size_t)(y + t.crop.t) * W + x + t.crop.l, o = (size_t)y * w + x;
            hole[o] = pending[pi], open[o] = !pending[pi];
            lum[o] = (rgb[pi * 3] * 299 + rgb[pi * 3 + 1] * 587 + rgb[pi * 3 + 2] * 114) / 1000.f;
        }
    auto a = chamfer(hole, w, h), b = chamfer(open, w, h);
    int tk = 0;
    for (size_t o = 0; o < a.size(); o++) if (hole[o] && a[o] < 60000 && a[o] > tk) tk = a[o];
    double diff = 0;
    long long pairs = 0;
    auto ring = [&](size_t o) { return open[o] && b[o] <= 3 * RING; };
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            size_t o = (size_t)y * w + x;
            if (!open[o]) continue;
            if (x + 1 < w && open[o + 1] && (ring(o) || ring(o + 1))) diff += std::fabs(lum[o] - lum[o + 1]), pairs++;
            if (y + 1 < h && open[o + w] && (ring(o) || ring(o + w))) diff += std::fabs(lum[o] - lum[o + w]), pairs++;
        }
    tex = pairs ? diff / pairs : 0, thick = tk / 3.0;
}

struct CleanStats { int lines = 0, flat = 0, tiles = 0, lama = 0; double mask_ms = 0, model_ms = 0, total_ms = 0;
    std::string per_tile;  // "WxH ms" of every model run, LaMa marked L
};

static void run_tile(std::vector<u8>& rgb, const std::vector<u8>& pending, const std::vector<int>& lab, int W, const Tile& t, bool lama) {
    int cw = t.crop.r - t.crop.l, ch = t.crop.b - t.crop.t;
    // Padded by symmetric reflection to a multiple of 64 (the web engine: 8), so few distinct shapes reach cuDNN.
    int q = lama ? 8 : 64, pw = (cw + q - 1) / q * q, ph = (ch + q - 1) / q * q;
    size_t pl = (size_t)pw * ph;
    std::vector<float> img(3 * pl), msk(pl);
    auto sym = [](int i, int n) { int m = i % (2 * n); return m < n ? m : 2 * n - m - 1; };
    for (int y = 0; y < ph; y++) {
        int sy = sym(y, ch) + t.crop.t;
        for (int x = 0; x < pw; x++) {
            size_t pi = (size_t)sy * W + (x < cw ? x : sym(x, cw)) + t.crop.l, o = (size_t)y * pw + x;
            img[o] = rgb[pi * 3] / 255.f, img[pl + o] = rgb[pi * 3 + 1] / 255.f, img[2 * pl + o] = rgb[pi * 3 + 2] / 255.f;
            msk[o] = pending[pi] ? 1.f : 0.f;
        }
    }
    int64_t s1[4] = {1, 3, ph, pw}, s2[4] = {1, 1, ph, pw};
    auto mi = cpu_mem();
    Ort::Value in[2] = {Ort::Value::CreateTensor<float>(mi, img.data(), img.size(), s1, 4),
                        Ort::Value::CreateTensor<float>(mi, msk.data(), msk.size(), s2, 4)};
    const char* inn[] = {"image", "mask"};
    const char* on[] = {"output"};
    GpuUse use;
    auto r = (lama ? G.lama : G.aot)->Run(run_options(lama), inn, in, 2, on, 1);
    const float* p = r[0].GetTensorMutableData<float>();
    for (int y = t.core.t; y < t.core.b; y++)
        for (int x = t.core.l; x < t.core.r; x++) {
            size_t pi = (size_t)y * W + x;
            if (!pending[pi] || !std::binary_search(t.comps.begin(), t.comps.end(), lab[pi])) continue;
            size_t lo = (size_t)(y - t.crop.t) * pw + (x - t.crop.l);
            for (int c = 0; c < 3; c++) rgb[pi * 3 + c] = (u8)(int)(std::min(1.f, std::max(0.f, p[c * pl + lo])) * 255.f);
        }
}

// Erases the lines from `rgb` (in place). `text`: the erased pixels; `groups`: page windows that hold them all.
static void clean_page(std::vector<u8>& rgb, int W, int H, const Layout& L, const std::vector<Poly>& polys, std::vector<u8>& text,
                       std::vector<Box>& groups, CleanStats& S) {
    double t0 = now_ms();
    int r = std::min(255, std::max(1, (int)std::floor(std::max(W, H) / 1024.0 * 6 + 0.5)));
    std::vector<Stamp> st;
    for (auto& p : polys) {
        Stamp s;
        if (stamp_poly(p, W, H, s)) st.push_back(std::move(s));
    }
    S.lines = (int)polys.size();
    text = closed_mask(st, W, H, r, groups);
    std::vector<u8> pending = text;
    if (L.ok) S.flat = fill_uniform(rgb, W, H, pending, text, L);
    std::vector<int> lab;
    std::vector<Tile> T = make_tiles(pending, W, H, lab);
    for (auto& t : T) std::sort(t.comps.begin(), t.comps.end());
    S.tiles = (int)T.size();
    std::vector<double> tex(T.size()), thick(T.size());
    parallel(T.size(), [&](size_t k) { tile_stats(rgb, pending, W, T[k], tex[k], thick[k]); });
    S.mask_ms = now_ms() - t0;
    double t1 = now_ms();
    for (size_t k = 0; k < T.size(); k++) {
        bool lama = tex[k] >= HYBRID_TEX && thick[k] >= HYBRID_THICK;
        S.lama += lama;
        double t = now_ms();
        try {
            run_tile(rgb, pending, lab, W, T[k], lama);
        } catch (const std::exception&) {  // LaMa takes several times the memory of AOT
            if (!lama) throw;
            S.lama--, lama = false;
            run_tile(rgb, pending, lab, W, T[k], false);
        }
        char b[64];
        std::snprintf(b, sizeof b, "%s%dx%d%s %.0f", k ? ", " : "", T[k].crop.r - T[k].crop.l, T[k].crop.b - T[k].crop.t, lama ? "L" : "", now_ms() - t);
        S.per_tile += b;
    }
    S.model_ms = now_ms() - t1;
    S.total_ms = now_ms() - t0;
}
